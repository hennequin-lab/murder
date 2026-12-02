(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* M5's cost gate, measured rather than argued: one step, one render, and the
   ratio the plan states (render at most 1.5 x a step at the [l] capacity and
   125 x 125).

   Both numbers here are the *eager* tensor programs, which is the measurement
   M5 made before the compiled path existed; the gate that governs is the
   compiled one, in `bench/jit.ml`. They are kept because an eager render is
   what a one-off still costs, and because a regression in the eager path is
   still a regression. *)

open Kinetix

let time label iterations f =
  ignore (f ());
  let t0 = Unix.gettimeofday () in
  for _ = 1 to iterations do
    ignore (f ())
  done;
  let dt = (Unix.gettimeofday () -. t0) /. Float.of_int iterations in
  (* Elapsed wall-clock time: [Sys.time] is processor time, which sums the
     threads a kernel runs on, so a parallel render would look slower than a
     serial step and the ratio the gate states would be meaningless. *)
  Printf.printf "  %-24s %8.3f ms\n%!" label (dt *. 1e3);
  dt

let () =
  let path =
    if Array.length Sys.argv > 1
    then Sys.argv.(1)
    else "packages/kinetix/data/levels/l/h4_cartpole.json"
  in
  let level = Level_io.read Nx.float32 path in
  let spec = level.Level.spec in
  let physics = level.Level.params.Params.physics in
  let pairing = Pairing.create spec in
  let config = Step.config spec in
  let control = Action.create Nx.float32 spec in
  let state = level.Level.state in
  let w, h = Pixel.image_size spec in
  Printf.printf
    "%s: %s, image %dx%d, cost %d shape-pixels\n%!"
    (Filename.basename path)
    (Format.asprintf "%a" Spec.pp spec)
    w
    h
    (Pixel.cost spec);
  let steps = 50 in
  let s =
    time "step (eager)" steps (fun () -> Step.step config pairing physics state control)
  in
  let r = time "render" steps (fun () -> Pixel.render spec state) in
  Printf.printf "  render / step = %.2f (the gate is 1.5)\n%!" (r /. s)
