(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Thrusters: a force applied at a point of a shape, along a direction.

    A thruster is a massless nozzle bolted to a body. Its direction is
    [rotation] in the body's frame, so it turns with the body; its strength is
    [power] times the action channel it listens to times
    {!Params.Physics.base_thruster_power}. Because it applies its impulse at a
    point away from the centroid, it also spins the body, and the impulse is
    divided between the two by the body's mass and inertia.

    A thruster acts once per step, before the solver, exactly like a motor: it
    is not a constraint, so nothing warm-starts it and no contact can cancel
    it. Which action channel it reads is [State.Binding.thruster], an array the
    environment owns; the per-thruster [thruster_binding] a level file also
    carries is redundant and ignored. *)

type ('a, 'd) t =
  { object_index : 'd Nx.int32_t (** [[n]], int32. Global index of the shape it pushes. *)
  ; position : 'a (** [[n;2]], the nozzle in the body's local frame. *)
  ; rotation : 'a (** [[n]], radians, in the body's frame. *)
  ; power : 'a (** [[n]], a multiplier on the channel's action. *)
  ; global_position : 'a
    (** [[n;2]], the nozzle in world coordinates. A cache the step
        refreshes at the end of every step. *)
  ; active : 'a (** [[n]], bool. An inactive thruster applies nothing. *)
  }
[@@deriving ptree]

(** The type for a thruster array whose numbers are ['s] on device set ['d]. *)
type ('s, 'd) h = ((float, 's, 'd) Nx.t, 'd) t

(** [create dtype ~num] is [num] inactive thrusters at [dtype] on the host. *)
val create : (float, 's) Nx.dtype -> num:int -> ('s, Nx.host) h

val cast : (float, 's2) Nx.dtype -> ('s, 'd) h -> ('s2, 'd) h
val place : 'e Nx.Placement.t -> ('s, 'd) h -> ('s, 'e) h

(** [num_slots t] is the length of the slot axis. *)
val num_slots : ('s, 'd) h -> int
