(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  --------------------------------------------------------------------------- *)

(* Which device should a step run on?

   A GPU's advantage is work per submission: one world at the training
   resolution is 296 875 shape-pixel evaluations a frame and a few hundred
   floats of physics, which is small enough that a GPU spends its time
   launching kernels. So this file measures the same programs on the host and on
   an AMD GPU of RDNA4 at three resolutions — the training grid, 125 x 125, and
   twice and four times that — and a 256-step rollout, which is the shape a
   training loop actually runs.

   Every number is a wall-clock best of [rounds], each call synced by reading a
   scalar back: a GPU submission is asynchronous, and a benchmark that does not
   read its result measures the launch and not the work. The first call of a
   program is its compile and is reported apart.

   There is a type-system wrinkle worth knowing, and it is why the two jitted
   programs below live in records with their device as a parameter: [Rune.jit]'s
   result has a device the caller chooses, and a lambda that closes over a
   device-typed value (`physics`, a compiled [Step.t]) generalises that device
   before it can be pinned. Passing the device-typed values as *arguments*, or
   storing the program in a record whose type names the device, is what pins it
   — which is exactly why {!Kinetix.Step.t} is a record.

   dune exec packages/kinetix/bench/device.exe -- packages/kinetix/data/levels/l/h4_cartpole.json *)

open Kinetix

let now () = Unix.gettimeofday ()

(* One value per lane: a leading axis of copies. The same world per lane
   measures throughput, which is what a step's cost per world is. *)
let stack_with ptree lanes v =
  Nx.Ptree.map
    ptree
    (fun _ x ->
       Nx.concatenate ~axis:0 (List.init lanes (fun _ -> Nx.unsqueeze ~axes:[ 0 ] x)))
    v

let stack lanes state = stack_with (State.ptree ()) lanes state

(* A renderer, and a rollout, as programs whose device is a type parameter. *)
type ('s, 'd) frame = { draw : ('s, 'd) State.s -> (float, 's, 'd) Nx.t }

type ('s, 'd) rollout =
  { roll :
      ('s, 'd) Params.physics -> ('s, 'd) State.s -> ('s, 'd) Action.c -> ('s, 'd) State.s
  }

let make_frame spec =
  let fn = Nx.Ptree.(State.ptree () @-> returns tensor) in
  { draw = Rune.jit fn (fun s -> Pixel.render spec s) }

let make_rollout config pairing rows =
  (* The physics, the state and the control are arguments, so the lambda closes
     over nothing that has a device. *)
  let fn =
    Nx.Ptree.(
      Params.Physics.ptree ()
      @-> State.ptree ()
      @-> Action.ptree ()
      @-> returns (State.ptree ()))
  in
  { roll =
      Rune.jit fn (fun physics state control ->
        let state, () =
          Rune.scan
            (State.ptree ())
            Nx.Ptree.tensor
            Nx.Ptree.unit
            (fun s _ -> Step.step config pairing physics s control, ())
            ~init:state
            rows
        in
        state)
  }

(* The batched step. The three device-typed values are the jitted function's
   *arguments* and not its closure, which is the same reason {!Step.compile}
   takes the parameters as arguments: a lambda that closed over them would
   generalise its device before the call site could pin it. The price is that
   the parameters and the control carry a lane axis too, which for a benchmark
   is exactly right and for a training loop is one replicated copy. *)
let batch_fn () =
  Nx.Ptree.(
    triple (Params.Physics.ptree ()) (State.ptree ()) (Action.ptree ())
    @-> returns (State.ptree ()))

let make_batched_step config pairing =
  Rune.jit
    (batch_fn ())
    (Rune.vmap (batch_fn ()) (fun (physics, state, control) ->
       Step.step config pairing physics state control))

let image_fn () =
  Nx.Ptree.(
    triple (Params.Physics.ptree ()) (State.ptree ()) (Action.ptree ()) @-> returns tensor)

let make_batched_step_frame spec config pairing =
  Rune.jit
    (image_fn ())
    (Rune.vmap (image_fn ()) (fun (physics, state, control) ->
       Pixel.render spec (Step.step config pairing physics state control)))

module Make (D : Nx.Devices) = struct
  let sync (s : (_, D.d) State.s) = Nx.item [] (Nx.sum s.State.polygon.position)

  let time ?(rounds = 5) f =
    ignore (f ());
    let best = ref infinity in
    for _ = 1 to rounds do
      let t0 = now () in
      ignore (f ());
      best := Float.min !best (now () -. t0)
    done;
    !best

  let compile f =
    let t0 = now () in
    ignore (f ());
    now () -. t0

  (* The batched step's position array at [lanes] worlds: one device's answer,
     for comparing two. *)
  let positions ~lanes ~spec ~level =
    let pairing = Pairing.create spec in
    let config = Step.config spec in
    let params = Params.place D.on level.Level.params in
    let control = Action.place D.on (Action.create Nx.float32 spec) in
    let p = (stack_with (Params.ptree ()) lanes params).Params.physics in
    let s = State.place D.on (stack lanes level.Level.state) in
    let c = stack_with (Action.ptree ()) lanes control in
    let step = make_batched_step config pairing in
    Nx.to_array (step (p, s, c)).State.polygon.position

  let report ~label ~spec ~level =
    let pairing = Pairing.create spec in
    let config = Step.config spec in
    let params = Params.place D.on level.Level.params in
    let physics = params.Params.physics in
    let control = Action.place D.on (Action.create Nx.float32 spec) in
    let state = State.place D.on level.Level.state in
    let compiled = Step.compile config pairing physics in
    let step (s : (Nx.float32_elt, D.d) State.s) = Step.run compiled physics s control in
    let frame = make_frame spec in
    let rows =
      Nx.place D.on (Nx.zeros (Nx.dtype level.Level.state.State.gravity) [| 256 |])
    in
    let rollout = make_rollout config pairing rows in
    let step_compile = compile (fun () -> step state)
    and frame_compile = compile (fun () -> frame.draw state)
    and rollout_compile = compile (fun () -> rollout.roll physics state control) in
    let t_step = time (fun () -> step state |> sync) in
    let t_frame =
      time (fun () -> frame.draw state |> fun i -> Nx.item [] (Nx.sum (Nx.get [ 0 ] i)))
    in
    let t_both =
      time (fun () ->
        frame.draw (step state) |> fun i -> Nx.item [] (Nx.sum (Nx.get [ 0 ] i)))
    in
    let t_rollout =
      time ~rounds:2 (fun () -> rollout.roll physics state control |> sync)
    in
    let w, h = Pixel.image_size spec in
    Printf.printf
      "| %s | %dx%d | %.2f | %.2f | %.3f | %.3f | %.3f | %.3f | %.2f |\n%!"
      label
      w
      h
      step_compile
      frame_compile
      (t_step *. 1e3)
      (t_frame *. 1e3)
      (t_both *. 1e3)
      (t_rollout *. 1e3 /. 256.)
      rollout_compile
end

(* The batched table: one program per row, a leading lane axis, per step-world.
   This is the row that decides whether a GPU pays — the step is a long chain of
   small kernels, and a lane's share of a batched kernel is where a GPU's
   parallelism finally has something to do. *)
module Batched (D : Nx.Devices) = struct
  let sync (s : (_, D.d) State.s) = Nx.item [] (Nx.sum s.State.polygon.position)

  let time ?(rounds = 3) f =
    ignore (f ());
    let best = ref infinity in
    for _ = 1 to rounds do
      let t0 = now () in
      ignore (f ());
      best := Float.min !best (now () -. t0)
    done;
    !best

  (* The batched step's position array at [lanes] worlds: one device's answer,
     for comparing two. *)
  let positions ~lanes ~spec ~level =
    let pairing = Pairing.create spec in
    let config = Step.config spec in
    let params = Params.place D.on level.Level.params in
    let control = Action.place D.on (Action.create Nx.float32 spec) in
    let p = (stack_with (Params.ptree ()) lanes params).Params.physics in
    let s = State.place D.on (stack lanes level.Level.state) in
    let c = stack_with (Action.ptree ()) lanes control in
    let step = make_batched_step config pairing in
    Nx.to_array (step (p, s, c)).State.polygon.position

  let report ~label ~spec ~level =
    Printf.printf
      "\n%s, batched (%s):\n%!"
      label
      (String.concat "," (List.map Rig.name (Nx.Devices.to_list D.v)));
    Printf.printf
      "| lanes | step (us/world) | step + image (us/world) |\n| ---: | ---: | ---: |\n%!";
    let pairing = Pairing.create spec in
    let config = Step.config spec in
    let params = Params.place D.on level.Level.params in
    let control = Action.place D.on (Action.create Nx.float32 spec) in
    let state = level.Level.state in
    List.iter
      (fun lanes ->
         let p = (stack_with (Params.ptree ()) lanes params).Params.physics in
         let s = State.place D.on (stack lanes state) in
         let c = stack_with (Action.ptree ()) lanes control in
         let step = make_batched_step config pairing in
         let both = make_batched_step_frame spec config pairing in
         let compile =
           let t0 = now () in
           ignore (step (p, s, c));
           now () -. t0
         in
         let t_step = time (fun () -> step (p, s, c) |> sync) in
         let t_both =
           time (fun () ->
             both (p, s, c) |> fun i -> Nx.item [] (Nx.sum (Nx.get [ 0 ] i)))
         in
         Printf.printf
           "| %d | %.1f | %.1f |\n%!"
           lanes
           (t_step *. 1e6 /. Float.of_int lanes)
           (t_both *. 1e6 /. Float.of_int lanes);
         if lanes = 1 then Printf.printf "  (compiling took %.2f s)\n%!" compile)
      [ 1; 8; 64; 256 ]
end

let () =
  let path = Sys.argv.(1) in
  let level = Level_io.read Nx.float32 path in
  let spec = level.Level.spec in
  Printf.printf
    "%s: %s\n\n%!"
    (Filename.basename path)
    (Format.asprintf "%a" Spec.pp spec);
  Printf.printf
    "| device | grid | step compile (s) | frame compile (s) | step (ms) | frame (ms) | \
     step+frame (ms) | rollout, a step (ms) | rollout compile (s) |\n\
     | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n\
     %!";
  let downscales = [ 4 (* 125 x 125 *); 2 (* 250 x 250 *); 1 (* 500 x 500 *) ] in
  let module Cpu = Make (Nx.Host) in
  List.iter
    (fun downscale -> Cpu.report ~label:"cpu" ~spec:{ spec with Spec.downscale } ~level)
    downscales;
  let module Cpu = Batched (Nx.Host) in
  Cpu.report ~label:"cpu" ~spec ~level;
  let want = Cpu.positions ~lanes:8 ~spec ~level in
  match Rig_gpus.open_ "amd:0" with
  | Error why -> Printf.printf "\nno AMD GPU: %s\n%!" why
  | Ok gpu ->
    let (module D) = Nx.devices ~kernels:(module Nx_amd) [ gpu ] in
    let module Gpu = Make (D) in
    List.iter
      (fun downscale ->
         Gpu.report
           ~label:("gpu " ^ Rig.arch gpu)
           ~spec:{ spec with Spec.downscale }
           ~level)
      downscales;
    let module Gpu = Batched (D) in
    Gpu.report ~label:("gpu " ^ Rig.arch gpu) ~spec ~level;
    let got = Gpu.positions ~lanes:8 ~spec ~level in
    let worst = ref 0. in
    Array.iteri (fun i x -> worst := Float.max !worst (Float.abs (x -. want.(i)))) got;
    Printf.printf
      "\n\
       the gpu and the host agree on 8 batched worlds: worst |diff| = %g over %d numbers\n\
       %!"
      !worst
      (Array.length want)
