(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The acceptance of the engine is physical law on tiny worlds, not parity with
   a recording: a free body falls by the discrete sum it should, a ball comes to
   rest on the floor inside the slop, two equal balls exchange momentum, and a
   thruster lifts by the impulse its channel names. Each test states its
   tolerance, and the tolerance is the accuracy the law has under semi-implicit
   Euler at 1/60 s. *)

open Windtrap
open Kinetix

let spec = Spec.small
let params = Params.default Nx.float32
let physics = params.Params.physics
let pairing = Pairing.create spec
let config = Step.config spec

(* The fixture's floor: the shipped arena puts the slab's top edge at
   [floor_offset + scene_size - 2 * scene_size] = ... computed by [Level.create],
   so tests read it back rather than hard-coding it. *)
let level () = Level.create Nx.float32 spec

let floor_top l =
  let body = l.Level.state.State.polygon in
  let y = Nx.to_array body.position in
  let v = Nx.to_array body.vertices in
  (* Slot 0's four vertices, world y, max. *)
  let top = ref neg_infinity in
  for k = 0 to 3 do
    let wy = y.((0 * 2) + 1) +. v.((((0 * 4) + k) * 2) + 1) in
    if wy > !top then top := wy
  done;
  !top

let step l =
  { l with
    Level.state =
      Step.step config pairing physics l.Level.state (Action.create Nx.float32 spec)
  }

let with_ball ?(position = 2.5, 3.) ?(radius = 0.2) ?(restitution = 0.) l =
  let l, _, _ = Level.add_circle l ~position ~radius ~restitution ~friction:0.5 () in
  l

let circle_state l slot =
  let body = l.Level.state.State.circle in
  (Nx.to_array body.position).(slot * 2), (Nx.to_array body.position).((slot * 2) + 1)

let velocity l slot =
  let body = l.Level.state.State.circle in
  (Nx.to_array body.velocity).(slot * 2), (Nx.to_array body.velocity).((slot * 2) + 1)

let no_gravity l =
  { l with
    Level.state = { l.Level.state with State.gravity = Nx.zeros Nx.float32 [| 2 |] }
  }

let test_free_fall () =
  (* Semi-implicit Euler: after [n] steps the drop is [g dt² n(n+1)/2], which is
     the ½gt² law plus the half-step that makes the integrator symplectic. *)
  let l = with_ball ~position:(2.5, 4.5) (level ()) in
  let y0 = snd (circle_state l 0) in
  let l = ref l in
  for _ = 1 to 10 do
    l := step !l
  done;
  let y = snd (circle_state !l 0) in
  let dt = Nx.item [] physics.Params.Physics.dt in
  let g = 9.81 in
  let drop = g *. dt *. dt *. (10. *. 11. /. 2.) in
  is_true
    ~msg:(Printf.sprintf "drop %g vs %g" drop (y0 -. y))
    (Float.abs (y0 -. y -. drop) <= 1e-4)

let test_rest_on_floor () =
  let l = with_ball ~position:(2.5, 1.5) ~radius:0.2 (level ()) in
  let top = floor_top l in
  let l = ref l in
  for _ = 1 to 200 do
    l := step !l
  done;
  let _, y = circle_state !l 0 in
  let _, vy = velocity !l 0 in
  let dt = Nx.item [] physics.Params.Physics.dt in
  let slop = Nx.item [] physics.Params.Physics.slop in
  let penetration = top -. (y -. 0.2) in
  is_true
    ~msg:
      (Printf.sprintf "penetration %g, slop %g, speed %g" penetration slop (Float.abs vy))
    (penetration <= slop +. (dt *. Float.abs vy) +. 1e-6)

let test_momentum () =
  (* Two equal circles on a line, one moving, one still, restitution one: the
     moving one stops and the other takes its velocity. *)
  let l = no_gravity (level ()) in
  let l, _, _ =
    Level.add_circle
      l
      ~position:(1.5, 2.)
      ~radius:0.2
      ~velocity:(1., 0.)
      ~restitution:1.
      ()
  in
  let l, _, _ =
    Level.add_circle
      l
      ~position:(2.1, 2.)
      ~radius:0.2
      ~velocity:(0., 0.)
      ~restitution:1.
      ()
  in
  let l = ref l in
  for _ = 1 to 30 do
    l := step !l
  done;
  let v1, _ = velocity !l 0
  and v2, _ = velocity !l 1 in
  is_true ~msg:(Printf.sprintf "v1 %g v2 %g" v1 v2) (Float.abs (v1 +. v2 -. 1.) <= 1e-3)

let test_thruster () =
  let l = no_gravity (level ()) in
  let l, _, index = Level.add_circle l ~position:(2.5, 2.5) ~radius:0.2 () in
  let l, _ =
    Level.add_thruster
      l
      ~object_index:index
      ~position:(0., 0.)
      ~rotation:(Float.pi /. 2.)
      ()
  in
  let state = l.Level.state in
  let r = 0.2 in
  let mass = Float.pi *. r *. r in
  let control = Action.create Nx.float32 spec in
  let control =
    { control with Action.thruster = Nx.ones Nx.float32 [| spec.Spec.num_thrusters |] }
  in
  let state = Step.step config pairing physics state control in
  let vx, vy =
    ( (Nx.to_array state.State.circle.velocity).(0)
    , (Nx.to_array state.State.circle.velocity).(1) )
  in
  let dt = Nx.item [] physics.Params.Physics.dt in
  let base = Nx.item [] physics.Params.Physics.base_thruster_power in
  let expected = base *. dt /. mass in
  is_true
    ~msg:(Printf.sprintf "lift %g expected %g (vx %g)" vy expected vx)
    (Float.abs (vy -. expected) <= 1e-3)

let () =
  ignore
  @@ run
       "step"
       [ test "a free body falls by the semi-implicit sum" test_free_fall
       ; test "a ball rests on the floor inside the slop" test_rest_on_floor
       ; test "two equal balls exchange momentum" test_momentum
       ; test "a thruster lifts by its impulse" test_thruster
       ]
