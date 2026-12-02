(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** One array of rigid bodies.

    Kinetix stores its polygons and its circles as two arrays of the same
    record type, with the fields that do not apply left at zero: a circle has
    no vertices, a polygon has no radius. The reason is the tensor program:
    one collision kernel runs over a pair type, and a pair type is a pair of
    arrays, so the code that solves a polygon-polygon pair and the code that
    solves a circle-circle pair differ in the manifold function and in nothing
    else.

    Every array has a leading slot axis of the container's length, so the same
    value batches: under {!Rune.vmap} the slot axis stays and a batch axis is
    added in front. Values are world quantities: a position is the centroid,
    which is also the centre of mass, because a Kinetix polygon is a uniform
    lamina with its centroid as the origin of its own frame. *)

type ('a, 'd) t =
  { position : 'a (** [[n;2]], the centroid in world coordinates. *)
  ; rotation : 'a (** [[n]], radians. It is not wrapped. *)
  ; velocity : 'a (** [[n;2]], the centroid velocity. *)
  ; angular_velocity : 'a (** [[n]], radians per second. *)
  ; inverse_mass : 'a
    (** [[n]]. Exactly [0.] means infinite mass, i.e. the body does not
        move under any force. Kinetix tests it with [= 0.], not with a
        tolerance, so a body is static or it is not. *)
  ; inverse_inertia : 'a
    (** [[n]], about the centroid. Exactly [0.] means infinite inertia. *)
  ; friction : 'a
    (** [[n]]. A contact's friction is the product of the two bodies' and
        {!Params.Physics.base_friction}. *)
  ; restitution : 'a
    (** [[n]], in [[0;1]]. A contact's restitution is the smaller of the
        two bodies', so a bouncy body against a dead one does not bounce. *)
  ; collision_mode : 'd Nx.int32_t
    (** [[n]], int32. [0] collides only with mode [2]; [1] collides with
        [1] and [2]; [2] collides with everything. Level geometry is mode
        [2], a draggable prop is [1] and a background decoration is [0]. *)
  ; active : 'a
    (** [[n]], bool. Inactive slots are the free list: a body is added to
        the first inactive slot, and every stage masks by it. *)
  ; n_vertices : 'd Nx.int32_t
    (** [[n]], int32. [0] on a circle, at least [3] on a polygon. *)
  ; vertices : 'a
    (** [[n;max_vertices;2]], local coordinates. Clockwise, first vertex
        top-left. Slots past [n_vertices] are zero and are excluded by the
        masks every geometric routine applies. *)
  ; radius : 'a (** [[n]]. [0.] on a polygon. *)
  }
[@@deriving ptree]

(** The type for a body array whose numbers are ['s] on device set ['d]. *)
type ('s, 'd) b = ((float, 's, 'd) Nx.t, 'd) t

(** {1:creation Creation} *)

(** [create dtype ~num ~max_vertices] is [num] inactive slots at [dtype] on the
    host: every number zero, every collides-with flag [1], every friction [1],
    every restitution [0]. It is the canvas a level is written on. *)
val create : (float, 's) Nx.dtype -> num:int -> max_vertices:int -> ('s, Nx.host) b

(** [cast dtype t] is [t] at [dtype]. *)
val cast : (float, 's2) Nx.dtype -> ('s, 'd) b -> ('s2, 'd) b

(** [place p t] is [t] on [p]. *)
val place : 'e Nx.Placement.t -> ('s, 'd) b -> ('s, 'e) b

(** {1:queries Queries} *)

(** [num_slots t] is the length of the slot axis. *)
val num_slots : ('s, 'd) b -> int

(** [num_active t] is how many slots are marked active. It reads the flags on
    the host and is for validation and for sizing a display, not for a step. *)
val num_active : ('s, Nx.host) b -> int

(** {1:geometry Geometry} *)

(** [world_vertices t] is [[n;max_vertices;2]], the polygon vertices rotated
    into world coordinates and translated to the centroid. Slots past
    [n_vertices] are whatever the rotation of a zero vector gives; a reader
    masks by {!val-active} and by [n_vertices].

    It is the one place the vertex convention is applied, so a renderer, a
    collision manifold and a diagnostic all agree about which corner is
    which. *)
val world_vertices : ('s, 'd) b -> (float, 's, 'd) Nx.t

(** [mass_properties ~n_vertices ~vertices] is the
    [(area, centroid_x, centroid_y, inertia)] of an unbatched polygon at unit
    density, in the polygon's own frame, or [None] when the vertices are
    degenerate. [vertices] is
    [n_vertices × 2] floats in the stored order, clockwise, first vertex
    top-left.

    The centroid is relative to the mean of the vertices, as Jax2D's is, so a
    level author who writes vertices around the origin gets a body whose
    [position] is the centroid the file records. This is authoring-time
    geometry: a step derives the same quantities as tensors in
    {!State.recompute_mass}. *)
val mass_properties
  :  (float, 's) Nx.dtype
  -> n_vertices:int
  -> vertices:float array
  -> (float * float * float * float) option

(** {1:recompute Mass and inertia} *)

(** [recompute_mass t ~density ~n_vertices] is [t] with [inverse_mass] and
    [inverse_inertia] replaced by the values its geometry and density imply:

    {v
      circle:  m = π r² ρ,        I = π r⁴ ρ / 4
      polygon: m = ρ Σ triangles, I = ρ Σ triangle second moments
    v}

    A body whose mass or inertia is zero has inverse zero, which is the
    convention that makes a fixated body static. [n_vertices] is passed
    separately because a circle's container has no vertex count.

    It is the operation a level needs after a generator or a mutator has moved
    a vertex, and the one a level file's [inverse_mass] field is checked
    against ({!Level.validate}). *)
val recompute_mass
  :  ('s, 'd) b
  -> density:(float, 's, 'd) Nx.t
  -> n_vertices:(float, 's, 'd) Nx.t
  -> ('s, 'd) b
