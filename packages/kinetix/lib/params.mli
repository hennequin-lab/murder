(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The numbers a step reads.

    Everything here is a scalar the physics uses as a number: the timestep, the
    Baumgarte gains, the motor and thruster powers, the clamps. They are
    tensors, not floats, so that a gradient can reach them and a step compiled
    for a device reads them where they live. A value that would size a program
    or cut a branch — a capacity, an iteration count, a warm-start flag — is in
    {!Spec} or {!Step.config} instead, never here.

    The layout follows Jax2D's [SimParams] and Kinetix's [EnvParams], which is
    one record in Kinetix; the split into {!Physics} and {!Task} is ours and
    says which layer reads a field. *)

(** {1:physics Physics} *)

module Physics : sig
  (** The simulation parameters: what {!Step} reads. *)

  type ('a, 'd) t =
    { dt : 'a (** [[]], seconds per physics step. Kinetix uses [1/60]. *)
    ; slop : 'a
      (** [[]], the penetration depth that produces no push. It is a
          distance, not a fraction. Kinetix uses [0.01]. *)
    ; baumgarte_joint_v : 'a
      (** [[]], the velocity gain of a joint row's positional bias. *)
    ; baumgarte_joint_p : 'a
      (** [[]], the position gain applied once per solver sweep, so a
          joint's position error is corrected [solver_iterations] times
          per step. *)
    ; baumgarte_fixed_joint_v : 'a
      (** [[]], the velocity gain of a fixed joint's angular row. *)
    ; baumgarte_joint_limit_v : 'a
      (** [[]], the velocity gain of a joint limit's angular row. *)
    ; baumgarte_collision : 'a
      (** [[]], the velocity gain of a contact's penetration bias. *)
    ; joint_stiffness : 'a
      (** [[]], softness of a joint row: how much of the relative velocity
          a joint holds back per sweep. Kinetix uses [0.6]. *)
    ; clip_position : 'a
      (** [[]], world coordinates are clamped to [±clip_position] after
          every step, which stops a NaN or a launch from poisoning a
          batch. Kinetix uses [15]. *)
    ; clip_velocity : 'a (** [[]], linear velocity clamp; [100]. *)
    ; clip_angular_velocity : 'a (** [[]], angular velocity clamp; [50]. *)
    ; base_motor_speed : 'a
      (** [[]], radians per second a motor's unit target means; [6]. *)
    ; base_motor_power : 'a
      (** [[]], the impulse a unit motor channel can deliver in one step;
          [900]. *)
    ; base_thruster_power : 'a
      (** [[]], newtons a unit thruster channel delivers; [10]. *)
    ; motor_decay : 'a
      (** [[]], how fast a motor gives up when it is power-limited; [0.1]. *)
    ; motor_joint_limit : 'a
      (** [[]], the angle a motor-driven joint is held inside, in radians;
          [0.1]. *)
    ; base_friction : 'a
      (** [[]], the coefficient a shape's [friction] multiplies; [0.4]. *)
    }
  [@@deriving ptree]

  (** [ptree ()] describes the physics half to the transformations: every number
      is a leaf, so it is what {!Rune.jit} compiles a step over. *)
  val ptree : unit -> (((float, 's, 'd) Nx.t, 'd) t, 'd) Nx.Ptree.t
end

(** {1:task Task} *)

module Task : sig
  (** The parameters the reward reads. They are separated from {!Physics} so
      that a gradient with respect to the dynamics does not walk the reward. *)

  type ('a, 'd) t =
    { dense_reward_scale : 'a
      (** [[]], the reward per unit of distance closed in one environment
          step. [0] turns the shaping off, which is how the sparse task is
          spelled. Kinetix's env presets use [0.2]. *)
    }
  [@@deriving ptree]

  (** [ptree ()] describes the task half to the transformations. *)
  val ptree : unit -> (((float, 's, 'd) Nx.t, 'd) t, 'd) Nx.Ptree.t
end

(** {1:params Parameters} *)

type ('a, 'd) t =
  { physics : ('a, 'd) Physics.t
  ; task : ('a, 'd) Task.t
  }
[@@deriving ptree]

(** The type for the physics half whose numbers are ['s] on device ['d]. *)
type ('s, 'd) physics = ((float, 's, 'd) Nx.t, 'd) Physics.t

(** The type for the task half whose numbers are ['s] on device ['d]. *)
type ('s, 'd) task = ((float, 's, 'd) Nx.t, 'd) Task.t

(** The type for parameters whose numbers are stored as ['s] on the device set
    ['d]. *)
type ('s, 'd) p = ((float, 's, 'd) Nx.t, 'd) t

(** The type for [float32] parameters, which is what a Kinetix level file
    holds and what the level sets are recorded at. *)
type 'd f32 = (Nx.float32_elt, 'd) p

(** [ptree ()] describes a parameter set to the transformations: every number
    is a leaf. *)
val ptree : unit -> (('s, 'd) p, 'd) Nx.Ptree.t

(** [default dtype] is Kinetix's default parameter set, every scalar at
    [dtype] on the host. It is the set the shipped levels record. *)
val default : (float, 's) Nx.dtype -> ('s, Nx.host) p

(** [with_dense_reward_scale t s] is [t] with the shaping scale replaced. It is
    the one field an experiment changes without rewriting a level. *)
val with_dense_reward_scale : ('s, 'd) p -> float -> ('s, 'd) p

(** [cast dtype t] is [t] with every scalar cast to [dtype]. Casting is a
    property of storage: nothing downstream knows which dtype it runs. *)
val cast : (float, 's2) Nx.dtype -> ('s, 'd) p -> ('s2, 'd) p

(** [place placement t] is [t] on [placement]. *)
val place : 'e Nx.Placement.t -> ('s, 'd) p -> ('s, 'e) p

(** [dtype t] is the storage dtype of [t]'s scalars. *)
val dtype : ('s, 'd) p -> (float, 's) Nx.dtype

(** [equal a b] is [true] when the two sets were built with the same dtype and
    placement and hold the same numbers. It is a host comparison: it reads
    every scalar out of the tensors, so it is for validation and tests, not for
    a loop. *)
val equal : ('s, 'd) p -> ('s, 'd) p -> bool

(** [validate t] is [Ok ()] when every scalar is finite and physically
    admissible — a positive timestep, non-negative gains, a positive clipping
    range — and [Error message] otherwise, naming the field. A level file can
    hold a nonsensical parameter and a step would silently produce NaN. *)
val validate : ('s, 'd) p -> (unit, string) result

(** [pp ppf t] formats the set as one line of the fields that differ from
    {!default}'s. *)
val pp : Format.formatter -> ('s, 'd) p -> unit
