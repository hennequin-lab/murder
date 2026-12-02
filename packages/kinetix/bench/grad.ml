(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Differentiable rollout benchmark and corpus check:
   1. [--corpus]: float64 central-difference table on all 10 levels of [s]
   (10 solver sweeps, horizon = 20), reporting per-level relative error and
   contact-switch events;
   2. [<suite> <horizon> <k>]: compiled reverse-mode [Rune.value_and_grad] and
   forward-mode [Sofo.Optim.sketch_jit] over a joint [Rollout.scan] stepping
   an RNN policy and a batch of worlds on the host and on RDNA4 ([amd:0]),
   checking host/GPU agreement at 64 lanes.

   Set [JITCACHE=0] when measuring cold compile times:
   dune exec packages/kinetix/bench/grad.exe -- --corpus
   JITCACHE=0 dune exec packages/kinetix/bench/grad.exe -- s 50 16 *)

open Nx
open Kinetix

let now () = Unix.gettimeofday ()

module Rnn = struct
  type ('a, _) params =
    { w_xh : 'a
    ; w_hh : 'a
    ; b_h : 'a
    ; w_hy : 'a
    ; b_y : 'a
    }
  [@@deriving ptree]

  module P = struct
    type ('a, 'd) t = ('a, 'd) params

    let walk = walk_params
  end

  let ptree () = Ptree.instantiate (module P)

  let init ~key dt ~obs_dim ~hid_dim ~act_dim =
    let open Infix in
    let keys = Rng.split ~n:4 key in
    let s n = Float.sqrt (1. /. Float.of_int n) in
    { w_xh = Rng.normal ~key:keys.(0) dt [| obs_dim; hid_dim |] *$ s obs_dim
    ; w_hh = Rng.normal ~key:keys.(1) dt [| hid_dim; hid_dim |] *$ (0.5 *. s hid_dim)
    ; b_h = zeros dt [| hid_dim |]
    ; w_hy = Rng.normal ~key:keys.(2) dt [| hid_dim; act_dim |] *$ (0.3 *. s hid_dim)
    ; b_y = full dt [| act_dim |] 0.25
    }

  let step theta h obs =
    let open Infix in
    let h_next = tanh ((obs *@ theta.w_xh) + (h *@ theta.w_hh) + theta.b_h) in
    let act = (tanh ((h_next *@ theta.w_hy) + theta.b_y) *$ 0.45) +$ 0.3 in
    h_next, act
end

let obs_dim spec =
  match Observation.shape `Symbolic_flat spec with
  | Observation.Tensor [| d |] -> d
  | _ -> failwith "unexpected symbolic_flat shape"

let replicate ptree lanes x =
  Ptree.map
    ptree
    (fun _ leaf ->
       concatenate ~axis:0 (List.init lanes (fun _ -> unsqueeze ~axes:[ 0 ] leaf)))
    x

(* Joint RNN + environment objective with per-step [Sofo.mse] marks on the 2-D
   goal offset and the continuous action channels. Marks are inert under
   [Rune.value_and_grad] and collected into the sketched GGN under
   [Sofo.Optim.sketch_jit], so one function serves both tables. *)
let per_lane_loss ~spec ~horizon ~batch_scale theta (params, state0, h0) =
  let (_final_carry, _h_last), step_losses =
    Rollout.scan
      spec
      ~action:`Continuous
      ~horizon
      ~carry:Ptree.tensor
      ~out:Ptree.tensor
      ~policy:(fun state h -> Rnn.step theta h (Observation.flat spec state))
      ~f:(fun out act ->
        let open Infix in
        let w_goal = out.Rollout.Outcome.alive *$ (batch_scale /. Float.of_int horizon) in
        let w_ctrl = out.alive *$ (1e-2 *. batch_scale /. Float.of_int horizon) in
        let goal_term =
          Sofo.mse ~w:w_goal ~target:(zeros_like out.goal_offset) out.goal_offset
        in
        let ch = Action.channels `Continuous spec act in
        let ctrl_term = Sofo.mse ~w:w_ctrl ~target:(zeros_like ch) ch in
        goal_term + ctrl_term)
      params
      state0
      h0
  in
  sum step_losses

let batched_loss ~spec ~horizon ~lanes theta (params, states, h0s) =
  let batch_scale = 1. /. Float.of_int lanes in
  let losses =
    Rune.vmap
      Ptree.(triple (Params.ptree ()) (State.ptree ()) tensor @-> returns tensor)
      (per_lane_loss ~spec ~horizon ~batch_scale theta)
      (params, states, h0s)
  in
  sum losses

let run_corpus () =
  let suite = Result.get_ok (Suite.of_name "s") in
  let names = Array.of_list suite.Suite.levels in
  let levels = Array.map (Level.cast float64) (Result.get_ok (Suite.load suite)) in
  let spec = suite.Suite.spec in
  let d_obs = obs_dim spec in
  let d_hid = 8 in
  let d_act = Spec.num_actions spec in
  let horizon = 20 in
  let params = Params.default float64 in
  let theta =
    Rnn.init ~key:(Rng.key 11) float64 ~obs_dim:d_obs ~hid_dim:d_hid ~act_dim:d_act
  in
  let dir =
    Rnn.init ~key:(Rng.key 29) float64 ~obs_dim:d_obs ~hid_dim:d_hid ~act_dim:d_act
  in
  let dir =
    let n = item [] (Ptree.norm (Rnn.ptree ()) float64 dir) in
    Ptree.scale (Rnn.ptree ()) (scalar float64 (1. /. n)) dir
  in
  let h0 = zeros float64 [| d_hid |] in
  Printf.printf
    "Corpus central-difference table on s (float64, horizon=%d, sweeps=%d, h=1e-6):\n\n%!"
    horizon
    spec.Spec.solver_iterations;
  Printf.printf
    "| level | jvp | central diff | abs err | rel err | |jvp - grad·u| | contacts |\n\
     | --- | ---: | ---: | ---: | ---: | ---: | --- |\n\
     %!";
  Array.iteri
    (fun i lvl ->
       let state0 = lvl.Level.state in
       let f th = per_lane_loss ~spec ~horizon ~batch_scale:1. th (params, state0, h0) in
       let _, grad = Rune.value_and_grad (Rnn.ptree ()) f theta in
       let _, dloss = Rune.jvp (Rnn.ptree ()) Ptree.tensor f theta dir in
       let jvp_v = item [] dloss in
       let gdot_v = item [] (Ptree.dot (Rnn.ptree ()) float64 grad dir) in
       let h = 1e-6 in
       let shift s = Ptree.axpy (Rnn.ptree ()) (scalar float64 s) dir theta in
       let trace_contacts th =
         let ticks = zeros float64 [| horizon |] in
         let _, per_step_contacts =
           Rune.scan
             (Ptree.pair (Rollout.Carry.ptree ()) Ptree.tensor)
             Ptree.tensor
             Ptree.tensor
             (fun (ec, hc) _ ->
                let hc, act =
                  Rnn.step th hc (Observation.flat spec ec.Rollout.Carry.state)
                in
                let ec, out = Rollout.step spec ~action:`Continuous params ec act in
                let c = ec.Rollout.Carry.state.State.contact in
                let flags =
                  concatenate
                    ~axis:0
                    [ reshape [| -1 |] c.Contact.polygon_polygon.active
                    ; reshape [| -1 |] c.Contact.circle_polygon.active
                    ; reshape [| -1 |] c.Contact.circle_circle.active
                    ; stack ~axis:0 [ out.alive; out.done_ ]
                    ]
                in
                (ec, hc), flags)
             ~init:(Rollout.init spec state0, h0)
             ticks
         in
         to_array per_step_contacts
       in
       let switched =
         not
           (Array.equal
              Float.equal
              (trace_contacts (shift h))
              (trace_contacts (shift (-.h))))
       in
       let fd = (item [] (f (shift h)) -. item [] (f (shift (-.h)))) /. (2. *. h) in
       let abs_err = Float.abs (jvp_v -. fd) in
       let rel =
         abs_err /. Float.max 1e-12 (Float.max (Float.abs fd) (Float.abs jvp_v))
       in
       Printf.printf
         "| `s/%s` | %+.6e | %+.6e | %.2e | %.2e | %.2e | %s |\n%!"
         names.(i)
         jvp_v
         fd
         abs_err
         rel
         (Float.abs (jvp_v -. gdot_v))
         (if switched then "switched" else "fixed"))
    levels

type snapshot =
  { grad_flat : float array
  ; c : float array
  ; ggn : float array
  }

module Bench (D : Nx.Devices) = struct
  let time ?(rounds = 5) f =
    let best = ref infinity in
    for _ = 1 to rounds do
      let t0 = now () in
      f ();
      best := Float.min !best (now () -. t0)
    done;
    !best

  let flatten_rnn (g : (D.d float32_t, D.d) Rnn.params) =
    Array.concat
      (List.map
         to_array
         [ reshape [| -1 |] g.w_xh
         ; reshape [| -1 |] g.w_hh
         ; reshape [| -1 |] g.b_h
         ; reshape [| -1 |] g.w_hy
         ; reshape [| -1 |] g.b_y
         ])

  let run_suite ~label ~spec ~level ~horizon ~k ~lanes_list =
    let d_obs = obs_dim spec in
    let d_hid = 16 in
    let d_act = Spec.num_actions spec in
    let theta_host =
      Rnn.init ~key:(Rng.key 0) float32 ~obs_dim:d_obs ~hid_dim:d_hid ~act_dim:d_act
    in
    let theta = Ptree.place (module Rnn.P) D.on theta_host in
    let aux_ptree = Ptree.(triple (Params.ptree ()) (State.ptree ()) tensor) in
    let last_snap = ref None in
    Printf.printf "\n### %s (horizon=%d, k=%d, hidden=%d)\n%!" label horizon k d_hid;
    Printf.printf
      "| lanes | grad compile (s) | grad replay (ms) | grad (us/step-world) | sofo \
       compile (s) | sofo replay (ms) | sofo (us/step-world) | loss | ||ggn||_F |\n\
       | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n\
       %!";
    List.iter
      (fun lanes ->
         let p_b =
           Params.place D.on (replicate (Params.ptree ()) lanes level.Level.params)
         in
         let s_b =
           State.place D.on (replicate (State.ptree ()) lanes level.Level.state)
         in
         let h_b = place D.on (zeros float32 [| lanes; d_hid |]) in
         let aux = p_b, s_b, h_b in
         let vag_jit =
           Rune.jit
             Ptree.(Rnn.ptree () @-> aux_ptree @-> returns (pair tensor (Rnn.ptree ())))
             (fun th a ->
                Rune.value_and_grad
                  (Rnn.ptree ())
                  (fun th' -> batched_loss ~spec ~horizon ~lanes th' a)
                  th)
         in
         let sync_vag (l, (g : _ Rnn.params)) =
           let v = item [] l +. item [] (sum g.w_hy) in
           v, g
         in
         let t0 = now () in
         let _, g_first = sync_vag (vag_jit theta aux) in
         let grad_compile = now () -. t0 in
         let grad_replay =
           time ~rounds:4 (fun () -> ignore (fst (sync_vag (vag_jit theta aux))))
         in
         let sketch_step =
           Sofo.Optim.sketch_jit
             ~k
             D.on
             (Rnn.ptree ())
             aux_ptree
             (batched_loss ~spec ~horizon ~lanes)
         in
         let state_sofo = Sofo.Optim.init ~key:(Rng.key 123) () in
         let sync_sofo (info : _ Sofo.Optim.step_info) =
           let l = item [] info.loss in
           let ggn_norm = Float.sqrt (item [] (sum (square info.ggn))) in
           l, ggn_norm, info
         in
         let t1 = now () in
         let loss_val, ggn_f, info_first =
           sync_sofo (sketch_step ~key:state_sofo.key ~aux theta)
         in
         let sofo_compile = now () -. t1 in
         let sofo_replay =
           time ~rounds:4 (fun () ->
             let st = Sofo.Optim.next state_sofo in
             ignore (sync_sofo (sketch_step ~key:st.key ~aux theta)))
         in
         last_snap
         := Some
              { grad_flat = flatten_rnn g_first
              ; c = to_array info_first.c
              ; ggn = to_array (reshape [| -1 |] info_first.ggn)
              };
         let step_worlds = Float.of_int (lanes * horizon) in
         Printf.printf
           "| %d | %.2f | %.2f | %.1f | %.2f | %.2f | %.1f | %.4f | %.4e |\n%!"
           lanes
           grad_compile
           (grad_replay *. 1e3)
           (grad_replay *. 1e6 /. step_worlds)
           sofo_compile
           (sofo_replay *. 1e3)
           (sofo_replay *. 1e6 /. step_worlds)
           loss_val
           ggn_f)
      lanes_list;
    Option.get !last_snap
end

let max_diff a b =
  let worst = ref 0. in
  Array.iteri (fun i x -> worst := Float.max !worst (Float.abs (x -. b.(i)))) a;
  !worst

let max_rel a b =
  let num = max_diff a b in
  let den = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 1e-12 a in
  num /. den

let () =
  if Array.length Sys.argv > 1 && String.equal Sys.argv.(1) "--corpus"
  then run_corpus ()
  else (
    let suite_name = if Array.length Sys.argv > 1 then Sys.argv.(1) else "s" in
    let horizon = if Array.length Sys.argv > 2 then int_of_string Sys.argv.(2) else 50 in
    let k = if Array.length Sys.argv > 3 then int_of_string Sys.argv.(3) else 16 in
    let suite = Result.get_ok (Suite.of_name suite_name) in
    let levels = Result.get_ok (Suite.load suite) in
    let level = levels.(Int.min 2 (Array.length levels - 1)) in
    let spec = suite.Suite.spec in
    Printf.printf "suite=%s: %s\n%!" suite_name (Format.asprintf "%a" Spec.pp spec);
    let module Cpu = Bench (Nx.Host) in
    let cpu_snap =
      Cpu.run_suite ~label:"cpu" ~spec ~level ~horizon ~k ~lanes_list:[ 1; 8; 64 ]
    in
    match Rig_gpus.open_ "amd:0" with
    | Error why -> Printf.printf "\nno AMD GPU: %s\n%!" why
    | Ok gpu ->
      let (module Gpu_dev) = Nx.devices ~kernels:(module Nx_amd) [ gpu ] in
      let module Gpu = Bench (Gpu_dev) in
      let gpu_snap =
        Gpu.run_suite
          ~label:("gpu " ^ Rig.arch gpu)
          ~spec
          ~level
          ~horizon
          ~k
          ~lanes_list:[ 1; 8; 64 ]
      in
      Printf.printf
        "\n\
         Host vs GPU agreement at 64 lanes, horizon=%d:\n\
        \  grad: max |diff| = %.3e, rel = %.3e (over %d params)\n\
        \  sofo c: max |diff| = %.3e, rel = %.3e (k = %d)\n\
        \  sofo ggn: max |diff| = %.3e, rel = %.3e (%d entries)\n\
         %!"
        horizon
        (max_diff cpu_snap.grad_flat gpu_snap.grad_flat)
        (max_rel cpu_snap.grad_flat gpu_snap.grad_flat)
        (Array.length cpu_snap.grad_flat)
        (max_diff cpu_snap.c gpu_snap.c)
        (max_rel cpu_snap.c gpu_snap.c)
        (Array.length cpu_snap.c)
        (max_diff cpu_snap.ggn gpu_snap.ggn)
        (max_rel cpu_snap.ggn gpu_snap.ggn)
        (Array.length cpu_snap.ggn))
