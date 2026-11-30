(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The world at one instant.

    A state is everything that changes when a world is stepped, and nothing
    that does not: the bodies, the joints, the thrusters, the accumulated
    contacts, the collision matrix, gravity, and the task layer's roles and
    bindings. A level is a state plus the parameters it was recorded with
    ({!Level}); an environment adds an action space, an observation and a
    reset ({!Env}).

    The record is deliberately flat rather than nested by layer. A step
    rewrites the simulation half and leaves the task half alone, and a reader
    of the code should be able to see that from the update, so the doc comments
    below say which group a field belongs to and {!simulation} and
    {!task} build the two halves when a stage wants one.

    Every array has a leading slot axis; a batch is an axis in front of it,
    which is what makes a batch of worlds one tensor. Nothing here is a tree:
    the engine never branches on data that changes the shape of a program. *)

(** {1:roles Roles} *)

module Role : sig
  (** What a shape *is*, for the reward and for the renderer.

      The task is one sentence — bring the green shape and the blue shape
      together without the green shape touching the red one — and a level
      says it by giving each shape a role. Role [2] is the goal pair, role
      [3] is the hazard, roles [0] and [1] are decoration and the agent's own
      parts. The reward is a function of the contact pairs whose roles
      multiply to [6] or [9] ({!Reward}). *)

  type ('a, 'd) t =
    { polygon : 'd Nx.int32_t (** [[P]] *)
    ; circle : 'd Nx.int32_t (** [[C]] *)
    ; polygon_highlighted : 'a
      (** [[P]], bool. Drawn with a highlight; a task-layer flag. *)
    ; circle_highlighted : 'a (** [[C]], bool. *)
    }
  [@@deriving ptree]

  type ('s, 'd) r = ((float, 's, 'd) Nx.t, 'd) t

  val create : (float, 's) Nx.dtype -> Spec.t -> ('s, Nx.host) r
  val cast : (float, 's2) Nx.dtype -> ('s, 'd) r -> ('s2, 'd) r
  val place : 'e Nx.Placement.t -> ('s, 'd) r -> ('s, 'e) r
end

(** {1:density Density} *)

module Density : sig
  (** Mass per unit area. The bodies' inverse masses are derived from these,
      not stored independently: a generator that changes a shape's size
      rederives mass from the same density, and the two cannot drift.

      The field is in the state because Kinetix mutates it (a distribution can
      draw a density range) and because a level file records it. *)

  type ('a, 'd) t =
    { polygon : 'a (** [[P]] *)
    ; circle : 'a (** [[C]] *)
    }
  [@@deriving ptree]

  type ('s, 'd) d = ((float, 's, 'd) Nx.t, 'd) t

  val create : (float, 's) Nx.dtype -> Spec.t -> ('s, Nx.host) d
  val cast : (float, 's2) Nx.dtype -> ('s, 'd) d -> ('s2, 'd) d
  val place : 'e Nx.Placement.t -> ('s, 'd) d -> ('s, 'e) d
end

(** {1:bindings Bindings} *)

module Binding : sig
  (** Which action channel each joint and thruster listens to.

      An action has [num_motor_bindings + num_thruster_bindings] components.
      A joint does not own one: it names a channel, and several joints may name
      the same one, which is how a single action drives a pair of legs. The
      mapping is per joint and per thruster because it is a property of the
      level, not of the joint's geometry. *)

  type ('a, 'd) t =
    { motor : 'd Nx.int32_t
      (** [[J]]: the channel a joint's motor reads, in
          [0 <= channel < num_motor_bindings]. *)
    ; thruster : 'd Nx.int32_t
      (** [[T]]: the channel a thruster reads, in
          [0 <= channel < num_thruster_bindings]. *)
    ; motor_auto : 'a
      (** [[J]], 0 or 1. A joint whose motor is automatic ignores the
          action and runs at full speed in the direction the level chose.
          It is how a level marks a part as not under the agent's control. *)
    }
  [@@deriving ptree]

  type ('s, 'd) b = ((float, 's, 'd) Nx.t, 'd) t

  val create : (float, 's) Nx.dtype -> Spec.t -> ('s, Nx.host) b
  val cast : (float, 's2) Nx.dtype -> ('s, 'd) b -> ('s2, 'd) b
  val place : 'e Nx.Placement.t -> ('s, 'd) b -> ('s, 'e) b
end

(** {1:state State} *)

type ('a, 'd) t =
  { polygon : ('a, 'd) Body.t (** simulation *)
  ; circle : ('a, 'd) Body.t (** simulation *)
  ; joint : ('a, 'd) Joint.t (** simulation *)
  ; thruster : ('a, 'd) Thruster.t (** simulation *)
  ; contact : ('a, 'd) Contact.t
    (** simulation. The manifolds of the last step, whose [acc_*] fields
        warm-start the next one. {!Collision.manifolds} overwrites the
        geometry and keeps the impulses; {!Step.run} writes the result back
        here. *)
  ; collision_matrix : 'a
    (** simulation, [[N;N]], 0 or 1. [matrix.(i).(j)] is whether shapes [i]
        and [j] may touch at all, where [N] is {!Spec.num_shapes} and the
        index of a circle is [num_polygons + its slot]. Bodies welded by a
        joint are excluded, or the pin would fight the contact that holds
        them together. It is data, not structure: a level file records it,
        and a joint's addition changes it. {!State.collision_matrix}
        derives it. *)
  ; gravity : 'a (** simulation, [[2]], world units per second squared. *)
  ; role : ('a, 'd) Role.t (** task *)
  ; density : ('a, 'd) Density.t (** simulation: mass is derived from it. *)
  ; binding : ('a, 'd) Binding.t (** task *)
  ; timestep : 'd Nx.int32_t
    (** task, 0-d. Environment steps taken in this episode. A tensor rather
        than an OCaml int, because a batched episode has one per lane. *)
  ; last_distance : 'a
    (** task, 0-d. The goal distance at the end of the previous environment
        step, for the dense reward, or [-1] when no distance has been
        measured yet in this episode. *)
  }
[@@deriving ptree]

(** The type for a state whose numbers are ['s] on the device set ['d]. *)
type ('s, 'd) s = ((float, 's, 'd) Nx.t, 'd) t

(** The type for a [float32] state, the dtype a level file holds. *)
type 'd f32 = (Nx.float32_elt, 'd) s

(** [ptree ()] describes a state to the transformations: every array and every
    index tensor is a leaf, so a state is what {!Rune.jit} compiles over and
    what {!Rune.vmap} maps. *)
val ptree : unit -> (((float, 's, 'd) Nx.t, 'd) t, 'd) Nx.Ptree.t

(** {1:creation Creation} *)

(** [create dtype spec] is an empty world at [spec]'s capacity: no active
    bodies, joints, thrusters or contacts, gravity [(0, -9.81)], the fixture
    slots inactive, every role zero and every density one.

    The collision matrix is [true] everywhere except on the diagonal and
    among the fixture slots, which is what {!collision_matrix} would derive
    from no joints. *)
val create : (float, 's) Nx.dtype -> Spec.t -> ('s, Nx.host) s

(** [cast dtype t] is [t] at [dtype]. Casting a world is a storage change, not
    a physical one: the same step runs on either. *)
val cast : (float, 's2) Nx.dtype -> ('s, 'd) s -> ('s2, 'd) s

(** [place p t] is [t] on [p]. *)
val place : 'e Nx.Placement.t -> ('s, 'd) s -> ('s, 'e) s

(** {1:layers Layers} *)

(** [simulation t] is [t] with the task half cleared: empty roles, unit
    densities, zeroed bindings, [timestep] zero and [last_distance] [-1]. It is
    what {!Step.run} operates on, and it is a copy of the record, not a
    projection, so a caller can pass it to a stage that takes a whole state. *)
val simulation : ('s, 'd) s -> ('s, 'd) s

(** [task_of t] is the task half of [t] with the simulation half cleared. It is
    the input shape of {!Reward}, so a reward can be differentiated with
    respect to the roles and bindings alone. *)
val task_of : ('s, 'd) s -> ('s, 'd) s

(** {1:derived Derived quantities} *)

(** [num_shapes spec] is {!Spec.num_shapes}. It is here because every index in
    a state is a shape index. *)
val num_shapes : Spec.t -> int

(** [select_position t index] is the position of the shapes [index], shaped
    [[…;2]]. [index] is an int32 tensor of global shape indices, so a joint
    array, a thruster array or a manifold pair list indexes in one gather.

    It is Jax2D's [select_shape] for the fields a stage needs; a caller that
    wants both position and rotation uses {!select_pose}. *)
val select_position : ('s, 'd) s -> 'd Nx.int32_t -> (float, 's, 'd) Nx.t

(** [select_pose t index] is [(position, rotation)] of the shapes [index]. *)
val select_pose
  :  ('s, 'd) s
  -> 'd Nx.int32_t
  -> (float, 's, 'd) Nx.t * (float, 's, 'd) Nx.t

(** [refresh_caches t] recomputes [joint.global_position] and
    [thruster.global_position] from the bodies' poses for every slot, as
    Jax2D's [recompute_global_joint_positions] does.

    The step does not call it: the solver refreshes the joint positions it
    solves, and the step refreshes the thruster positions at its end. It is an
    authoring and display operation, for a generator that has just moved a body
    or an editor that has just moved a joint. *)
val refresh_caches : ('s, 'd) s -> ('s, 'd) s

(** [collision_matrix t] is the [[N;N]] bool matrix a state should carry:
    [true] off the diagonal, [false] among the fixture slots, and [false]
    between any two shapes a joint connects. It is the one place the rule
    lives; {!Level.add_joint} and {!permute} both use it. *)
val collision_matrix : ('s, 'd) s -> (float, 's, 'd) Nx.t

(** [recompute_mass t] is [t] with every active body's inverse mass and inverse
    inertia rederived from its geometry, its [density] and
    {!Body.recompute_mass}. A fixated body stays fixated: the derivation is
    masked by the body's own [inverse_mass = 0], so a level can pin a shape and
    then resize it.

    A level needs it after a generator, a mutator or an editor has changed a
    vertex or a density, which is why it is a state operation and not part of
    {!Step}. *)
val recompute_mass : ('s, 'd) s -> ('s, 'd) s

(** [clip t physics] clamps every position to [±clip_position], every linear
    velocity to [±clip_velocity] and every angular velocity to
    [±clip_angular_velocity], as Jax2D's [clip_state] does. The step calls it
    after integrating.

    It is a guard, not a solver: its job is to keep a divergent lane of a batch
    from turning into NaN for every lane, and to keep a fast body inside the
    world. *)
val clip : ('s, 'd) s -> ('s, 'd) Params.physics -> ('s, 'd) s

(** {1:permute Permutation} *)

(** [permute spec key t] is [t] with the entity order reshuffled: the fixture slots
    stay, the other polygons and the circles are permuted together into one new
    order, and the joints and thrusters are permuted and relabelled so that
    every index still points at the same shape.

    This is Kinetix's [permute_state], the augmentation that stops a model
    from keying on slot order, and it is why a joint's and a thruster's index
    are data and not structure. The mapping is a tensor program, so it runs
    under vmap on a batch of levels.

    A permutation that swapped two shapes without relabelling would be a
    different level; every index a level records — joints, thrusters, the
    collision matrix — is carried through. The roles and the highlighted flags
    travel with the shapes, so a permuted level has the same task. *)
val permute : Spec.t -> 'd Nx.Rng.key -> ('s, 'd) s -> ('s, 'd) s

(** {1:printing Printing} *)

(** [pp ppf t] formats a summary: the active body, joint, thruster and contact
    counts, the timestep and the goal distance. It reads tensors out of the
    state, so it needs a host state and is for a terminal, a test failure and a
    log line. *)
val pp : Format.formatter -> ('s, Nx.host) s -> unit

(** [validate t spec] is [Ok ()] when [t]'s arrays have the shapes [spec]
    implies and its contents are admissible — indices inside their arrays,
    bindings inside their channel counts, finite positions — and
    [Error message] otherwise, naming the array and the slot. It is what
    {!Level.load} runs on a file before returning it, and the first thing to
    call when a step produces NaN.

    It is a host check over a host state; it reads every slot. *)
val validate : ('s, Nx.host) s -> Spec.t -> (unit, string) result
