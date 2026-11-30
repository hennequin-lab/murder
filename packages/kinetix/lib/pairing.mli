(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Which shapes may touch which, as index tables.

    The candidate pairs are a property of the capacity, not of the world, so
    they are computed once from a {!Spec} and carried: a step should never
    rebuild them. That is the same split MuJoCo takes between its geom-pair
    table and its data; the difference is that here every pair of a type is a
    slot, so the tables are dense and the pair's own geometry decides whether
    the slot is live.

    Two filters are already applied here, because both are structural:

    - a pair of **fixture** slots is not a candidate: the floor, the two walls
      and the ceiling are polygons that overlap at the corners by construction
      and would otherwise fight each other every step;
    - a shape is never its own candidate.

    What is *not* applied here is the level's own wiring: that two shapes are
    welded by a joint, or that one of them is a background decoration that
    collides with nothing but the fixture. Those are data — a level file
    records them — so they are masks applied when the manifold is built
    ({!Collision.manifolds}), not entries missing from the table. *)

type t

(** The type for a pair table. It holds host integers and is shared by every
    step of a world at its capacity. *)

(** [create spec] is the table of [spec]:

    {v
      polygon_polygon: for i < j, minus the fixture block  = rr rows
      circle_polygon:  every (circle, polygon)              = cr rows
      circle_circle:   for i < j                            = cc rows
    v}

    The order is Jax2D's: polygon pairs in row-major order with the fixture
    block skipped, circle-polygon pairs circle-major, circle-circle pairs with
    the first index smaller. It matters, because an impulse applied to slot
    [k] is applied in that order and Gauss-Seidel is order-dependent. A test
    that compares a solved state against a recorded one has to keep it. *)
val create : Spec.t -> t

(** [spec t] is the capacity the table was built from. A table is a constant of
    a capacity, and a compiled step needs the capacity as well as the pairs, so
    it travels with them rather than beside them. *)
val spec : t -> Spec.t

(** [polygon_polygon t] is the [rr] pairs of polygon slots. Both indices are
    polygon slots, so they index {!Body} arrays directly. A pair carries two
    manifolds; slot [k] of {!Contact.polygon_polygon} belongs to pair [k]. *)
val polygon_polygon : t -> (int * int) array

(** [circle_polygon t] is the [cr] pairs [(circle, polygon)]: the first index
    is a circle slot, the second a polygon slot. *)
val circle_polygon : t -> (int * int) array

(** [circle_circle t] is the [cc] pairs of circle slots. *)
val circle_circle : t -> (int * int) array

(** [num_manifolds t] is the length of each table, in the order
    {!Spec.num_manifolds} documents. *)
val num_manifolds : t -> int * int * int

type kind =
  [ `Polygon_polygon (** see {!polygon_polygon} *)
  | `Circle_polygon (** see {!circle_polygon} *)
  | `Circle_circle (** see {!circle_circle} *)
  ]

(** [shape_indices t kind] is [kind]'s table renumbered into the unified shape
    index a joint or a thruster uses — the circle of a pair becomes
    [num_polygons + its slot] — so a stage that reads a shape's role or pose
    once can gather by pair.

    The slot tables above are what a manifold function uses, because it indexes
    {!Body} arrays directly; this one is what {!Reward} uses, because a role is
    an array over all shapes. The two are the same pairing, renamed. *)
val shape_indices : t -> kind -> (int * int) array

(** [equal a b] is [true] iff the tables have the same pairs in the same order.
    Two worlds share a compiled step only when their tables agree. *)
val equal : t -> t -> bool

(** [pp ppf t] formats the three counts. *)
val pp : Format.formatter -> t -> unit
