(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type colour = float * float * float

type mark =
  | Dot of
      { at : float * float
      ; radius : int
      ; colour : colour
      }
  | Segment of
      { from : float * float
      ; to_ : float * float
      ; colour : colour
      }
  | Label of
      { at : float * float
      ; text : string
      ; colour : colour
      }

type t = mark list

let empty = []

(* The three stops of the penetration ramp: touching, half the slop, and a
   hundredth of a world unit, which is where a solver that is fighting itself
   shows up. Interpolating between them is what makes a deep contact read as red
   rather than as "a contact". The slop is Kinetix's [0.01]: an overlay has no
   [Params] argument, and a window that was handed different parameters would
   shift the amber stop, not the red one. *)
let touching = 0., 204., 0.
let amber = 255., 191., 0.
let deep = 255., 51., 51.
let grey = 160., 160., 160.
let blue = 0., 102., 204.
let cyan = 0., 255., 255.

let lerp (r1, g1, b1) (r2, g2, b2) t =
  r1 +. (t *. (r2 -. r1)), g1 +. (t *. (g2 -. g1)), b1 +. (t *. (b2 -. b1))

let penetration_colour ~slop depth =
  let half = slop /. 2. in
  if Float.is_nan depth || depth <= 0.
  then touching
  else if depth <= half
  then lerp touching amber (depth /. half)
  else lerp amber deep (Float.min 1. ((depth -. half) /. 0.01))

let dot x y radius colour = Dot { at = x, y; radius; colour }

(* The active manifolds, one dot each, over the three pair types. *)
let contacts _spec (state : ('s, Nx.host) Kinetix.State.s) =
  let slop = 0.01 in
  let one (m : ('s, Nx.host) Kinetix.Contact.Manifold.m) =
    let active = Nx.to_array m.Kinetix.Contact.Manifold.active in
    let point = Nx.to_array m.point in
    let penetration = Nx.to_array m.penetration in
    let pairs = (Nx.shape m.penetration).(0) in
    let slots = (Nx.shape m.penetration).(1) in
    let dots = ref [] in
    for pair = 0 to pairs - 1 do
      for slot = 0 to slots - 1 do
        let k = (pair * slots) + slot in
        if active.(k) <> 0.
        then
          dots
          := dot
               point.(2 * k)
               point.((2 * k) + 1)
               2
               (penetration_colour ~slop penetration.(k))
             :: !dots
      done
    done;
    List.rev !dots
  in
  let m = state.Kinetix.State.contact in
  one m.Kinetix.Contact.polygon_polygon @ one m.circle_polygon @ one m.circle_circle

(* A body's angular velocity as a chord of a small circle about its centroid:
   the angle it would turn through in the drawn interval, at a readable radius. *)
let chord ~scale x y rotation angular =
  let radius = 0.1 in
  let sweep = Float.min Float.pi (angular *. scale) in
  let at angle = x +. (radius *. cos angle), y +. (radius *. sin angle) in
  rotation, rotation +. sweep, at

let velocities ?(scale = 0.1) _spec (state : ('s, Nx.host) Kinetix.State.s) =
  let segments = ref [] in
  let body ~position ~rotation ~velocity ~angular ~inverse_mass =
    let px = Nx.to_array position
    and v = Nx.to_array velocity
    and rot = Nx.to_array rotation
    and ang = Nx.to_array angular
    and inv = Nx.to_array inverse_mass in
    Array.iteri
      (fun i m ->
         if m <> 0.
         then (
           let x = px.(2 * i)
           and y = px.((2 * i) + 1) in
           segments
           := Segment
                { from = x, y
                ; to_ = x +. (v.(2 * i) *. scale), y +. (v.((2 * i) + 1) *. scale)
                ; colour = blue
                }
              :: !segments;
           let start, stop, at = chord ~scale x y rot.(i) ang.(i) in
           let a = at start
           and b = at stop in
           segments := Segment { from = a; to_ = b; colour = cyan } :: !segments))
      inv
  in
  let b = state.Kinetix.State.polygon in
  body
    ~position:b.position
    ~rotation:b.rotation
    ~velocity:b.velocity
    ~angular:b.angular_velocity
    ~inverse_mass:b.inverse_mass;
  let b = state.Kinetix.State.circle in
  body
    ~position:b.position
    ~rotation:b.rotation
    ~velocity:b.velocity
    ~angular:b.angular_velocity
    ~inverse_mass:b.inverse_mass;
  List.rev !segments

let resolution spec =
  let left, right, bottom, top = Kinetix.Sample.floor_extent spec in
  [ Segment { from = left, bottom; to_ = right, bottom; colour = grey }
  ; Segment { from = right, bottom; to_ = right, top; colour = grey }
  ; Segment { from = right, top; to_ = left, top; colour = grey }
  ; Segment { from = left, top; to_ = left, bottom; colour = grey }
  ]

let status spec (state : ('s, Nx.host) Kinetix.State.s) =
  let left, _, bottom, top = Kinetix.Sample.floor_extent spec in
  ignore bottom;
  let info = Kinetix.Reward.info spec state in
  let timestep = Nx.item [] state.Kinetix.State.timestep in
  let distance = Nx.item [] info.Kinetix.Reward.distance in
  let solved = Nx.item [] info.Kinetix.Reward.solved <> 0. in
  let text =
    Printf.sprintf
      "t=%ld  d=%.2f  %s"
      timestep
      distance
      (if solved then "solved" else "not solved")
  in
  [ Label { at = left +. 0.05, top -. 0.2; text; colour = 0., 0., 0. } ]

(* [all]'s labels shadow the two functions of the same name, so they are bound
   once under other names. *)
let contact_marks = contacts
let velocity_marks = velocities

let all ?(velocities = true) ?(contacts = true) spec state =
  status spec state
  @ resolution spec
  @ (if contacts then contact_marks spec state else [])
  @ if velocities then velocity_marks spec state else []
