(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Joints: the pin between two shapes, its motor, and its limits.

    A joint connects shape [a_index] to shape [b_index], both named by
    *global* shape index — a polygon is its slot, a circle is
    [num_polygons + its slot] — and remembers where it attaches in each body's
    own frame. One joint type serves three behaviours:

    - a **pin** holds the two attach points together and lets the bodies turn
      about it. Its linear rows are solved every sweep;
    - a **fixed** joint ([is_fixed_joint]) additionally holds the *relative
      angle* at [rotation], with its own angular row;
    - a **limited** joint ([motor_has_joint_limits]) holds the relative angle
      inside [[min_rotation];[max_rotation]] with an angular row per violated
      side.

    A joint may carry a **motor**: a target angular velocity (in units of
    {!Params.Physics.base_motor_speed}) and a power budget (in units of
    {!Params.Physics.base_motor_power}). A motor acts once per step, before the
    solver, as an impulse split between the two bodies; it is not a row and is
    not warm-started. The acceleration the previous step's motor produced is
    kept in [acc_impulse] and [acc_r_impulse], which is what warm starting
    reads.

    [motor_binding] in a level file is not the channel: the channel of a joint
    is [State.Binding.motor], an array the environment owns. Kinetix writes
    both and reads only the array; {!Level_io} writes the per-joint field as
    zero and ignores it on read. *)

type ('a, 'd) t =
  { a_index : 'd Nx.int32_t (** [[n]], int32. Global index of the first shape. *)
  ; b_index : 'd Nx.int32_t (** [[n]], int32. Global index of the second shape. *)
  ; a_position : 'a (** [[n;2]], the attach point in [a]'s local frame. *)
  ; b_position : 'a (** [[n;2]], the attach point in [b]'s local frame. *)
  ; global_position : 'a
    (** [[n;2]], the attach point in world coordinates. A cache: the step
        refreshes it for the slots it solves, and
        {!State.refresh_caches} refreshes all of them for a display or a
        generator. *)
  ; active : 'a (** [[n]], bool. *)
  ; acc_impulse : 'a
    (** [[n;2]], the linear impulse the last step applied at the joint.
        Warm starting reads it and the next step's first sweep overwrites
        it. *)
  ; acc_angular_impulse : 'a (** [[n]], the same for the angular row. *)
  ; motor_speed : 'a
    (** [[n]], the motor's target angular velocity in units of
        {!Params.Physics.base_motor_speed}. The sign is the direction: a
        negative channel turns the joint the other way. *)
  ; motor_power : 'a
    (** [[n]], the motor's budget in units of
        {!Params.Physics.base_motor_power}. *)
  ; motor_on : 'a
    (** [[n]], bool. A joint whose motor is off still holds its bodies
        together; it just does not drive them. *)
  ; limited : 'a (** [[n]], bool. Whether the angle range below applies. *)
  ; min_rotation : 'a (** [[n]], radians. *)
  ; max_rotation : 'a (** [[n]], radians. *)
  ; is_fixed : 'a (** [[n]], bool. Whether the relative angle is held. *)
  ; rotation : 'a (** [[n]], the reference relative angle of a fixed joint. *)
  }
[@@deriving ptree]

(** The type for a joint array whose numbers are ['s] on device set ['d]. *)
type ('s, 'd) j = ((float, 's, 'd) Nx.t, 'd) t

(** [create dtype ~num] is [num] inactive joints at [dtype] on the host, with
    every motor off and every limit absent. An active joint that a level does
    not configure is a pin with no motor. *)
val create : (float, 's) Nx.dtype -> num:int -> ('s, Nx.host) j

val cast : (float, 's2) Nx.dtype -> ('s, 'd) j -> ('s2, 'd) j
val place : 'e Nx.Placement.t -> ('s, 'd) j -> ('s, 'e) j

(** [ptree ()] describes a joint array to the transformations: every array is
    a leaf, so a joint record is a value a {!Rune.scan} can carry. *)
val ptree : unit -> (('s, 'd) j, 'd) Nx.Ptree.t

(** [num_slots t] is the length of the slot axis. *)
val num_slots : ('s, 'd) j -> int
