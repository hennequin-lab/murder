(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The fixed capacities and the compile-time shape of a world.

    A Kinetix world is a fixed number of slots: [num_polygons] polygons,
    [num_circles] circles, [num_joints] joints and [num_thrusters] thrusters.
    A level uses a prefix of each array and marks the rest inactive, so one
    tensor program runs every level of a size and a batch of levels is one
    stack of tensors. The discipline is the one a physics engine pays for
    [vmap] and [jit]; it is why a level is a stack of arrays rather than a
    tree of bodies.

    These values decide every array shape, every loop bound and every
    candidate pair list. They are host integers, read once, and never derived
    from data: a value read out of a tensor cannot size a program.

    The three presets are Kinetix's own: {!small}, {!medium} and {!large}
    match the [s], [m] and [l] level directories shipped in [data/levels]. *)

type t =
  { num_polygons : int
  ; num_circles : int
  ; num_joints : int
  ; num_thrusters : int
  ; max_vertices : int (** vertices stored per polygon; Kinetix writes 4 *)
  ; num_static_fixated : int
    (** leading polygon slots that are the level's fixture: floor, walls
        and ceiling. They never collide with each other, which is what
        makes the fixture cheap. *)
  ; num_motor_bindings : int (** motor channels an action addresses; a joint names one *)
  ; num_thruster_bindings : int (** thruster channels an action addresses *)
  ; num_shape_roles : int
    (** role codes in use: the goal pair and the hazard pair index into
        them in {!Reward}. *)
  ; max_timesteps : int (** the episode budget an environment enforces *)
  ; frame_skip : int (** physics steps per environment step *)
  ; solver_iterations : int (** Gauss-Seidel sweeps per step *)
  ; solver_batch : int
    (** manifolds solved per batched sweep. It changes the order the
        impulses are applied in, so it changes the numbers; it is here
        rather than in a build flag because a level file records it. *)
  ; warm_start : bool (** carry impulses between steps and between sweeps *)
  ; screen : int * int (** pixel observation canvas, [(width, height)] *)
  ; downscale : int (** the pixel observation is [screen / downscale] *)
  ; pixels_per_unit : int (** world units to pixels, before [downscale] *)
  ; max_shape_size : float
    (** the largest half-extent a procedural generator draws, in world
        units; the pixel renderer also uses it to size its background
        patches *)
  }

(** [default] is Kinetix's default capacity: 12 polygons, 12 circles, 12
    joints, 12 thrusters, 4 vertices, 4 fixated polygons, 16 solver batch,
    10 iterations and a 500×500 screen at 100 pixels per unit, downscaled by
    4. It is the capacity the Kinetix editor writes when it has not been told
    otherwise, and not one of the three level-set presets. *)
val default : t

(** [small] is the capacity of the [s] level set: 5 polygons, 2 circles, 1
    joint, 1 thruster, 4 motor and 2 thruster bindings, 2 physics steps per
    environment step. *)
val small : t

(** [medium] is the capacity of the [m] level set: 6, 3, 2, 2. *)
val medium : t

(** [large] is the capacity of the [l] level set: 12, 4, 6, 2. *)
val large : t

(** [locomotion] is the capacity of the locomotion sampler: 10 polygons, 2
    circles, 6 joints, 1 thruster, with the same bindings, screen and solver
    settings as the three level-set presets. *)
val locomotion : t

(** [equal a b] is [true] iff the two capacities agree on every field. A
    compiled step may be shared between two worlds only when it holds. *)
val equal : t -> t -> bool

(** [pp ppf s] formats the capacity on one line, as
    [P=12 C=4 J=6 T=2 V=4]. *)
val pp : Format.formatter -> t -> unit

(** {1:derived Derived counts} *)

(** [num_shapes s] is [num_polygons + num_circles]: the number of shape slots
    a joint, a thruster or a symbolic observation indexes. *)
val num_shapes : t -> int

(** [num_actions s] is [num_motor_bindings + num_thruster_bindings], the width
    of a continuous or multi-discrete action. *)
val num_actions : t -> int

(** [num_manifolds s] is [(rr, cr, cc)], the number of collision slots of each
    pair type, before the second slot of a polygon pair:

    - [rr] is [P (P-1) / 2] minus the fixated pairs [SF (SF-1) / 2], because
      the fixture never collides with itself;
    - [cr] is [C × P];
    - [cc] is [C (C-1) / 2].

    A polygon pair carries two manifolds, so its arrays have shape
    [[rr; 2; …]] where the other two have [[n; …]]. *)
val num_manifolds : t -> int * int * int

(** [num_solver_batches s] is the number of [{!solver_batch}]-sized sweeps
    each pair type needs, [(rr, cr, cc)]. It is the innermost loop bound of
    {!Solver.contacts}; a sweep solves a strided slice of the live manifolds,
    so the active ones are spread across the batches. *)
val num_solver_batches : t -> int * int * int

(** [num_incident_slots s] is [num_manifolds s |> rr × 2 + cr + cc], the number
    of contact manifolds a step can have. *)
val num_incident_slots : t -> int

(** [validate s] is [Ok ()] when the capacity can describe a world and
    [Error message] otherwise. It rejects capacities a program cannot be
    built from — fewer than three polygons (the fixture needs a floor and two
    walls), fewer than three vertices, a fixated count above the polygon count,
    a non-positive solver or screen size — and it names the field and the value
    in the message. *)
val validate : t -> (unit, string) result
