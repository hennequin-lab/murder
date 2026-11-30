(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* M8's batch question, measured: does one compiled program with a leading lane
   axis beat one world per call, and from which lane count?

   Every number is the steady-state cost of the program — the best of many short
   rounds, with the median beside it — because a single call on a shared machine
   measures the machine as much as the program. The per-world column is the
   batched cost divided by the lane count, so a row is comparable with the row
   above it.

   The program is `Rune.jit (Rune.vmap f)`: the map inside the compile, which is
   one program whose arrays carry a lane axis. `Rune.vmap (jit f)` — a map over
   an already compiled program — is the composition a training loop that
   already holds a `Step.t` would write, and it is a different program; the plan
   asks for the first, so the second is not timed here.

   dune exec packages/kinetix/bench/batch.exe -- packages/kinetix/data/levels/l/h4_cartpole.json *)

open Kinetix

let ptree = Nx.Ptree.(State.ptree () @-> returns (State.ptree ()))
let image_ptree = Nx.Ptree.(State.ptree () @-> returns tensor)

(* [stack lanes state] is [state] with a leading axis of [lanes] copies: one
   world per lane. The same world [lanes] times measures throughput, not
   diversity, which is what a step's cost per world is. *)
let stack lanes state =
  Nx.Ptree.map
    (State.ptree ())
    (fun _ x ->
       Nx.concatenate ~axis:0 (List.init lanes (fun _ -> Nx.unsqueeze ~axes:[ 0 ] x)))
    state

let time label f =
  let t0 = Unix.gettimeofday () in
  let v = f () in
  Printf.printf "  %-30s %9.2f ms\n%!" label ((Unix.gettimeofday () -. t0) *. 1e3);
  v

let batch ?(rounds = 30) ?(iterations = 3) label f =
  ignore (f ());
  let run () =
    let t0 = Unix.gettimeofday () in
    for _ = 1 to iterations do
      ignore (f ())
    done;
    (Unix.gettimeofday () -. t0) *. 1e3 /. Float.of_int iterations
  in
  let samples = Array.init rounds (fun _ -> run ()) in
  Array.sort Float.compare samples;
  let best = samples.(0)
  and median = samples.(Array.length samples / 2) in
  Printf.printf
    "  %-30s %10.3f ms   best of %d, median %8.3f\n%!"
    label
    best
    rounds
    median;
  best

let () =
  let path = Sys.argv.(1) in
  let level = Level_io.read Nx.float32 path in
  let spec = level.Level.spec in
  let physics = level.Level.params.Params.physics in
  let pairing = Pairing.create spec in
  let config = Step.config spec in
  let control = Action.create Nx.float32 spec in
  let state = level.Level.state in
  let dt = Nx.dtype state.State.gravity in
  let at = Nx.beside state.State.gravity in
  Printf.printf "%s: %s\n%!" (Filename.basename path) (Format.asprintf "%a" Spec.pp spec);
  (* Two forms of the same function: the traced one [f]/[g], which is what a
     lane map compiles, and the compiled one [f_c]/[g_c], which is what a
     training loop that already holds a [Step.t] calls. The single-world
     baseline must be the compiled form, or the table compares a compiled batch
     with an eager step. *)
  let f s = Step.step config pairing physics s control in
  let g s = Pixel.render spec (f s) in
  let compiled = Step.compile config pairing physics in
  let f_c s = Step.run compiled physics s control in
  let render_c = Rune.jit image_ptree (fun s -> Pixel.render spec s) in
  let g_c s = render_c (f_c s) in
  Printf.printf
    "\nOne world, one call, both the compiled step and the compiled render:\n%!";
  let single = batch "step" (fun () -> f_c state) in
  let single_image = batch "step + render" (fun () -> g_c state) in
  Printf.printf
    "\nOne program per row, a lane axis, per step-world (best of 30 rounds):\n\n%!";
  Printf.printf
    "| lanes | step (us) | per world (us) | step+image (us) | per world (us) | per world \
     / single step | per world / single image |\n\
     | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n\
     %!";
  List.iter
    (fun lanes ->
       let batched = stack lanes state in
       let rounds = if lanes >= 128 then 10 else 30 in
       let iterations = if lanes >= 128 then 1 else 3 in
       let step_batched = Rune.jit ptree (Rune.vmap ptree f) in
       let image_batched = Rune.jit image_ptree (Rune.vmap image_ptree g) in
       if lanes = 1
       then (
         ignore (time "step: trace + compile" (fun () -> step_batched batched));
         ignore (time "step + image: trace + compile" (fun () -> image_batched batched)));
       let step = batch ~rounds ~iterations "step" (fun () -> step_batched batched) in
       let image =
         batch ~rounds ~iterations "step + render" (fun () -> image_batched batched)
       in
       let per_world x = x *. 1e3 /. Float.of_int lanes in
       Printf.printf
         "| %d | %.1f | %.1f | %.1f | %.1f | %.2f | %.2f |\n%!"
         lanes
         (step *. 1e3)
         (per_world step)
         (image *. 1e3)
         (per_world image)
         (per_world step /. (single *. 1e3))
         (per_world image /. (single_image *. 1e3)))
    [ 1; 2; 4; 8; 16; 32; 64; 128; 256; 512 ];
  (* A rollout: 256 steps, one compile, the lanes carried through both the scan
     and the images. This is the number a training loop quotes. The step that
     renders keeps the image alive by folding its corner pixel into the scan's
     output, so the renderer is not dead code. *)
  Printf.printf "\nA 256-step rollout, one compile:\n%!";
  List.iter
    (fun lanes ->
       let batched = stack lanes state in
       let rows = Nx.place at (Nx.zeros dt [| 256 |]) in
       let rollout s =
         let final, () =
           Rune.scan
             (State.ptree ())
             Nx.Ptree.tensor
             Nx.Ptree.unit
             (fun s _ -> f s, ())
             ~init:s
             rows
         in
         final
       in
       let with_image s =
         let final, _ =
           Rune.scan
             (State.ptree ())
             Nx.Ptree.tensor
             Nx.Ptree.tensor
             (fun s _ ->
                let s = f s in
                let image = Pixel.render spec s in
                s, Nx.reshape [| 1 |] (Nx.get [ 0; 0; 0 ] image))
             ~init:s
             rows
         in
         final
       in
       let run = Rune.jit ptree (Rune.vmap ptree rollout) in
       let run_image = Rune.jit ptree (Rune.vmap ptree with_image) in
       ignore (time "rollout: trace + compile" (fun () -> run batched));
       let t =
         batch ~rounds:10 ~iterations:1 "rollout, step only" (fun () -> run batched)
       in
       ignore (time "rollout: trace + compile" (fun () -> run_image batched));
       let ti =
         batch ~rounds:10 ~iterations:1 "rollout, step + image" (fun () ->
           run_image batched)
       in
       (* [t] and [ti] are milliseconds for the whole rollout: 256 steps on
          [lanes] worlds. Per step-world is therefore a division by
          [256 * lanes], and a rate is that divided by a millisecond. *)
       let worlds = 256. *. Float.of_int lanes in
       Printf.printf
         "  %3d worlds: %7.1f us a step-world, %7.1f us a step-world with an image; \
          %8.0f step-worlds/s, %8.0f images/s\n\
          %!"
         lanes
         (t *. 1e3 /. worlds)
         (ti *. 1e3 /. worlds)
         (worlds /. (t /. 1e3))
         (worlds /. (ti /. 1e3)))
    [ 1; 8; 64 ]
