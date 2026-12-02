(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* [Step.run] is [Step.step] compiled, so the two must agree: same operations,
   same order, same numbers. This is the oracle every optimisation of the
   compiled path is held to — in particular the [Rune.scan]s of [doc/plan.md]
   §M8, which must change the graph and not the physics. A failure here means
   the two paths diverged, which no tolerance in the solver can excuse. *)

open Windtrap
open Kinetix

let spec = Spec.small
let physics = (Params.default Nx.float32).Params.physics
let pairing = Pairing.create spec
let config = Step.config spec

(* A world with a contact in it: a ball resting on the floor and a prop beside
   it, so the comparison covers gravity, one manifold pair and the solver. *)
let level () =
  let l = Level.create Nx.float32 spec in
  let l, _, _ = Level.add_circle l ~position:(2.5, 2.) ~radius:0.2 ~role:1 () in
  let l, _, _ = Level.add_rectangle l ~position:(1.5, 0.6) ~dimensions:(0.4, 0.4) () in
  l

let test_agreement () =
  let control = Action.create Nx.float32 spec in
  let l = level () in
  let compiled = Step.compile config pairing physics in
  let eager = ref l.Level.state
  and compiled_state = ref l.Level.state in
  for _ = 1 to 50 do
    eager := Step.step config pairing physics !eager control;
    compiled_state := Step.run compiled physics !compiled_state control
  done;
  let check name (get : ('s, 'd) State.s -> (float, 's, 'd) Nx.t) =
    let want = Nx.to_array (get !eager)
    and got = Nx.to_array (get !compiled_state) in
    Array.iteri
      (fun i x ->
         let y = got.(i) in
         let tol = 1e-5 *. Float.max 1. (Float.abs x) in
         is_true
           ~msg:(Printf.sprintf "%s[%d]: eager %.9g, compiled %.9g" name i x y)
           (Float.abs (x -. y) <= tol))
      want
  in
  check "polygon position" (fun s -> s.State.polygon.position);
  check "polygon velocity" (fun s -> s.polygon.velocity);
  check "circle position" (fun s -> s.circle.position);
  check "circle velocity" (fun s -> s.circle.velocity);
  check "angular velocity" (fun s -> s.polygon.angular_velocity)

(* A batch is one program with a leading lane axis, and a lane must compute
   what a call on that world computes — including the renderer, which reads
   shapes to split the concatenated polygon-and-circle arrays. That read is the
   reason this test exists: it is the place where a batched world would silently
   become a batched *slot* if the lane axis were visible to [Nx.shape]. *)
let stack lanes state =
  Nx.Ptree.map
    (State.ptree ())
    (fun _ x ->
       Nx.concatenate ~axis:0 (List.init lanes (fun _ -> Nx.unsqueeze ~axes:[ 0 ] x)))
    state

let check_lanes
      ~msg
      lanes
      (single : (float, _, Nx.host) Nx.t)
      (got : (float, _, Nx.host) Nx.t)
  =
  let want = Nx.to_array single
  and batched = Nx.to_array got in
  let n = Array.length want in
  for lane = 0 to lanes - 1 do
    for i = 0 to n - 1 do
      let x = want.(i)
      and y = batched.((lane * n) + i) in
      let tol = 1e-5 *. Float.max 1. (Float.abs x) in
      is_true
        ~msg:(Printf.sprintf "%s, lane %d [%d]: %.9g against %.9g" msg lane i x y)
        (Float.abs (x -. y) <= tol)
    done
  done

let test_batch () =
  let lanes = 8 in
  let control = Action.create Nx.float32 spec in
  let l = level () in
  let state = l.Level.state in
  let batched = stack lanes state in
  let step_ptree = Nx.Ptree.(State.ptree () @-> returns (State.ptree ())) in
  let stepped =
    Rune.vmap step_ptree (fun s -> Step.step config pairing physics s control) batched
  in
  let single = Step.step config pairing physics state control in
  check_lanes
    ~msg:"batched step, position"
    lanes
    single.State.polygon.position
    stepped.State.polygon.position;
  check_lanes
    ~msg:"batched step, velocity"
    lanes
    single.polygon.velocity
    stepped.polygon.velocity;
  check_lanes
    ~msg:"batched step, circle"
    lanes
    single.circle.position
    stepped.circle.position;
  (* The renderer, over the same lanes. *)
  let render_ptree = Nx.Ptree.(State.ptree () @-> returns tensor) in
  let images = Rune.vmap render_ptree (fun s -> Pixel.render spec s) batched in
  let image = Pixel.render spec state in
  check_lanes ~msg:"batched render" lanes image images

let () =
  ignore
  @@ run
       "compiled"
       [ test "a compiled step is the eager step" test_agreement
       ; test "a batch of worlds is the same step per lane" test_batch
       ]
