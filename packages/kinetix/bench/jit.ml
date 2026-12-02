open Kinetix

(* A bare array as a ptree: one parameter position, no fixed arrays. *)
module Bare = struct
  type ('a, 'd) t = 'a

  let walk c x = Nx.Ptree.Walk.leaf c x
end

(* A single call is not a measurement: a page fault, a migration to another
   core and another process's GC all land in one, and on a shared machine the
   ratio this file reports moves by half between two runs of the same binary.
   A [batch] is therefore the *best* of many short rounds — the steady-state
   cost of the program uncontaminated by contention — with the median beside it
   so a reader can see how contended the machine was. A best far below the
   median is a lower bound on the cost, which is the direction a budget wants
   to be uncertain in. *)
let time label f =
  let t0 = Unix.gettimeofday () in
  let v = f () in
  Printf.printf "  %-30s %9.2f ms\n%!" label ((Unix.gettimeofday () -. t0) *. 1e3);
  v

let batch ?(rounds = 50) ?(iterations = 4) label f =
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
  Printf.printf "  %-30s %9.2f ms   best of %d, median %6.2f\n%!" label best rounds median;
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
  Printf.printf "%s: %s\n%!" (Filename.basename path) (Format.asprintf "%a" Spec.pp spec);
  let compiled = Step.compile config pairing physics in
  let run () = Step.run compiled physics state control in
  ignore (time "step: trace + compile" run);
  let step_ms = batch "step: each call" run in
  let eager_ms =
    batch "step: eager" (fun () -> Step.step config pairing physics state control)
  in
  (* The renderer, compiled the same way: one signature, one array out. *)
  let render =
    Rune.jit
      (Nx.Ptree.( @-> )
         (State.ptree ())
         (Nx.Ptree.returns (Nx.Ptree.instantiate (module Bare))))
      (fun state -> Pixel.render spec state)
  in
  ignore (time "render: trace + compile" (fun () -> render state));
  let render_ms = batch "render: each call" (fun () -> render state) in
  let eager_render_ms = batch "render: eager" (fun () -> Pixel.render spec state) in
  Printf.printf
    "  render / step (compiled) = %.2f, (eager) = %.2f\n%!"
    (render_ms /. step_ms)
    (eager_render_ms /. eager_ms)
