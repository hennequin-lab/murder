(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type kind =
  [ `Continuous
  | `Discrete
  | `Multi_discrete
  ]

let pp_kind ppf = function
  | `Continuous -> Format.pp_print_string ppf "continuous"
  | `Discrete -> Format.pp_print_string ppf "discrete"
  | `Multi_discrete -> Format.pp_print_string ppf "multi_discrete"

let kind_of_string = function
  | "continuous" -> Ok `Continuous
  | "discrete" -> Ok `Discrete
  | "multi_discrete" -> Ok `Multi_discrete
  | s ->
    Format.kasprintf
      (fun m -> Error m)
      "%s is not an action kind: expected continuous, discrete or multi_discrete"
      s

type space =
  { shape : int array
  ; lo : float array
  ; hi : float array
  ; integer : bool
  }

let space kind spec =
  let mb = spec.Spec.num_motor_bindings
  and tb = spec.Spec.num_thruster_bindings in
  let n = mb + tb in
  match kind with
  | `Continuous ->
    { shape = [| n |]
    ; lo = Array.init n (fun i -> if i < mb then -1. else 0.)
    ; hi = Array.make n 1.
    ; integer = false
    }
  | `Discrete ->
    { shape = [||]
    ; lo = [| 0. |]
    ; hi = [| Float.of_int ((2 * mb) + 1 + tb) |]
    ; integer = true
    }
  | `Multi_discrete ->
    { shape = [| n |]
    ; lo = Array.make n 0.
    ; hi = Array.init n (fun i -> if i < mb then 3. else 2.)
    ; integer = true
    }

type ('a, 'd) t =
  { motor : 'a
  ; thruster : 'a
  }
[@@deriving ptree]

type ('s, 'd) c = ((float, 's, 'd) Nx.t, 'd) t
type ('a, 'd) desc = ('a, 'd) t

module Desc = struct
  type ('a, 'd) t = ('a, 'd) desc

  let walk = walk
end

let ptree () = Nx.Ptree.instantiate (module Desc)

let create dt spec =
  { motor = Nx.zeros dt [| spec.Spec.num_joints |]
  ; thruster = Nx.zeros dt [| spec.Spec.num_thrusters |]
  }

let cast dt t = { motor = Nx.cast dt t.motor; thruster = Nx.cast dt t.thruster }

let place : type s e dev. e Nx.Placement.t -> (s, dev) c -> (s, e) c =
  fun p x -> Nx.Ptree.place (module Desc) p x

(* A one-element scatter: an index outside the vector writes nothing, which is
   what the reference's [.at[].set] does with [which_idx = action / 2] on the
   no-op and thruster categories. *)
let set1 ~dtype index value vector =
  Nx.scatter
    ~axis:0
    (Nx.reshape [| 1 |] (Nx.cast Nx.int64 index))
    (Nx.reshape [| 1 |] (Nx.cast dtype value))
    vector

(* The reference's [convert_discrete_actions], as a tensor program. The
   categories are: motor channel [a/2] at direction [a % 2], then the no-op at
   [2 MB], then one category per thruster channel. *)
let discrete_channels ~dt ~mb ~tb action =
  let n = mb + tb in
  (* The category is an integer, but every derived quantity is easier to write
     in floats: [index] is [action / 2] and [direction] is [action % 2] mapped
     to [-1; +1]. *)
  let a = Nx.cast dt action in
  let zeros = Vec2.zeros ~like:action [| n |] in
  let index = Nx.floor (Nx.mul_s a 0.5) in
  let direction = Nx.sub_s (Nx.mul_s (Nx.sub a (Nx.mul_s index 2.)) 2.) 1. in
  let motor = set1 ~dtype:dt index direction zeros in
  let motor =
    Nx.where (Nx.less_s a (Float.of_int (2 * mb))) motor (Nx.zeros_like motor)
  in
  let thruster_index =
    Nx.add_s (Nx.sub_s a (Float.of_int ((2 * mb) + 1))) (Float.of_int mb)
  in
  let one = Vec2.ones ~like:action [| 1 |] in
  let thrusters =
    Nx.scatter ~axis:0 (Nx.reshape [| 1 |] (Nx.cast Nx.int64 thruster_index)) one motor
  in
  Nx.where (Nx.greater_s a (Float.of_int (2 * mb))) thrusters motor

(* The reference's [convert_multi_discrete_actions]: a motor category is off,
   forward or backward; a thruster category is off or on. *)
let multi_discrete_channels ~dt ~mb ~tb action =
  let a = Nx.cast dt action in
  let motor =
    Nx.where
      (Nx.equal_s a 1.)
      (Nx.ones_like a)
      (Nx.where (Nx.equal_s a 2.) (Nx.full_like a (-1.)) (Nx.zeros_like a))
  in
  let thruster = Nx.where (Nx.equal_s a 0.) (Nx.zeros_like a) (Nx.ones_like a) in
  Nx.concatenate
    ~axis:0
    [ Nx.slice [ Nx.R (0, mb) ] motor; Nx.slice [ Nx.R (mb, mb + tb) ] thruster ]

let channels kind spec action =
  let dt = Nx.dtype action in
  let mb = spec.Spec.num_motor_bindings
  and tb = spec.Spec.num_thruster_bindings in
  let raw =
    match kind with
    | `Continuous -> action
    | `Discrete -> discrete_channels ~dt ~mb ~tb action
    | `Multi_discrete -> multi_discrete_channels ~dt ~mb ~tb action
  in
  let motors = Nx.clamp ~min:(-1.) ~max:1. (Nx.slice [ Nx.R (0, mb) ] raw) in
  let thrusters = Nx.clamp ~min:0. ~max:1. (Nx.slice [ Nx.R (mb, mb + tb) ] raw) in
  Nx.concatenate ~axis:0 [ motors; thrusters ]

let process kind spec (state : ('s, 'd) State.s) action =
  let mb = spec.Spec.num_motor_bindings
  and tb = spec.Spec.num_thruster_bindings in
  let decoded = channels kind spec action in
  let motors = Nx.slice [ Nx.R (0, mb) ] decoded in
  let thrusters = Nx.slice [ Nx.R (mb, mb + tb) ] decoded in
  let motor = Nx.take ~axis:0 (Nx.cast Nx.int64 state.binding.motor) motors in
  let thruster = Nx.take ~axis:0 (Nx.cast Nx.int64 state.binding.thruster) thrusters in
  let motor =
    Nx.where (Nx.not_equal_s state.binding.motor_auto 0.) (Nx.ones_like motor) motor
  in
  { motor; thruster }

let effort (state : ('s, 'd) State.s) (control : ('s, 'd) c) =
  let active_shapes =
    Nx.concatenate ~axis:0 [ state.polygon.active; state.circle.active ]
  in
  let inverse_masses =
    Nx.concatenate ~axis:0 [ state.polygon.inverse_mass; state.circle.inverse_mass ]
  in
  let motor =
    let joint = state.joint in
    if (Nx.shape joint.a_index).(0) = 0
    then control.motor
    else (
      let im_a = Vec2.gather_rows joint.a_index inverse_masses
      and im_b = Vec2.gather_rows joint.b_index inverse_masses
      and act_a = Vec2.gather_rows joint.a_index active_shapes
      and act_b = Vec2.gather_rows joint.b_index active_shapes in
      let mobile = Vec2.indicator control.motor (Nx.not_equal_s (Nx.add im_a im_b) 0.) in
      let mask =
        Nx.mul
          mobile
          (Nx.mul
             (Nx.mul joint.active (Nx.mul act_a act_b))
             (Nx.mul
                joint.motor_on
                (Nx.mul
                   (Nx.rsub_s 1. joint.is_fixed)
                   (Nx.rsub_s 1. state.binding.motor_auto))))
      in
      Nx.mul control.motor mask)
  in
  let thruster =
    let h = state.thruster in
    if (Nx.shape h.object_index).(0) = 0
    then control.thruster
    else (
      let im = Vec2.gather_rows h.object_index inverse_masses
      and act = Vec2.gather_rows h.object_index active_shapes in
      let mobile = Vec2.indicator control.thruster (Nx.not_equal_s im 0.) in
      Nx.mul control.thruster (Nx.mul mobile (Nx.mul h.active act)))
  in
  Nx.concatenate ~axis:0 [ motor; thruster ]

let noop kind spec dt =
  let mb = spec.Spec.num_motor_bindings
  and tb = spec.Spec.num_thruster_bindings in
  match kind with
  | `Continuous | `Multi_discrete -> Nx.zeros dt [| mb + tb |]
  | `Discrete -> Nx.scalar dt (Float.of_int (2 * mb))

let sample kind spec dt key =
  let p = Nx.Rng.placement key in
  let draw shape = Nx.Rng.uniform_at p ~key dt shape in
  let mb = spec.Spec.num_motor_bindings
  and tb = spec.Spec.num_thruster_bindings in
  let n = mb + tb in
  match kind with
  | `Continuous ->
    let u = draw [| n |] in
    let box = Nx.sub_s (Nx.mul_s u 2.) 1. in
    let motors = Nx.slice [ Nx.R (0, mb) ] box in
    let thrusters = Nx.abs (Nx.slice [ Nx.R (mb, n) ] box) in
    Nx.concatenate ~axis:0 [ motors; thrusters ]
  | `Discrete ->
    let u = draw [||] in
    let categories = Float.of_int ((2 * mb) + 1 + tb) in
    Nx.floor (Nx.mul_s u categories)
  | `Multi_discrete ->
    let u = draw [| n |] in
    let dims =
      Nx.place
        (Nx.Rng.placement key)
        (Nx.create dt [| n |] (Array.init n (fun i -> if i < mb then 3. else 2.)))
    in
    Nx.floor (Nx.mul u dims)

let valid_mask spec (state : ('s, Nx.host) State.s) =
  let mb = spec.Spec.num_motor_bindings
  and tb = spec.Spec.num_thruster_bindings in
  let n = mb + tb in
  let mask = Array.make n 0. in
  let joints =
    ( Nx.to_array state.binding.motor
    , Nx.to_array state.joint.active
    , Nx.to_array state.joint.is_fixed )
  in
  let nb =
    Array.length
      (let a, _, _ = joints in
       a)
  in
  for j = 0 to nb - 1 do
    let channel, active, fixed = joints |> fun (c, a, f) -> c.(j), a.(j), f.(j) in
    if active <> 0. && fixed = 0.
    then (
      let k = Int32.to_int channel in
      if k >= 0 && k < mb then mask.(k) <- 1.)
  done;
  let thrusters = Nx.to_array state.binding.thruster, Nx.to_array state.thruster.active in
  let nt = Array.length (fst thrusters) in
  for t = 0 to nt - 1 do
    let channel, active = (fun (c, a) -> c.(t), a.(t)) thrusters in
    if active <> 0.
    then (
      let k = mb + Int32.to_int channel in
      if k >= mb && k < n then mask.(k) <- 1.)
  done;
  Nx.create (Nx.dtype state.gravity) [| n |] mask
