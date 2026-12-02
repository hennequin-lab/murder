(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Contact manifolds, accumulated.

    A Kinetix contact is not an object: it is a slot in one of three arrays,
    one per pair type, and a slot exists whether or not the pair touches at
    this instant. What makes a contact real is its [active] flag, which
    {!Collision.manifolds} writes from the geometry. That is what lets a step
    be one traced program: the number of contacts never changes, only the
    flags do.

    Two things are carried between steps. The first is the impulse the pair
    took, [acc_normal] and [acc_tangent], which is what warm starting applies
    at the start of the next step — it is an accumulator in the solver's sense,
    written on every sweep and read at the next step. The second is
    [restitution_target], the normal velocity the pair had when it was still
    approaching, scaled by the restitution; a restitution impulse must not
    read a velocity the solver has already changed, so the value is frozen
    when the manifold is built.

    A polygon-polygon pair carries **two** manifolds, because a rectangle on a
    rectangle touches along an edge and needs two points to resist rotation. A
    circle pair carries one. The slot count is a shape, not a type: the same
    functions run over both. *)

module Manifold : sig
  (** One array of manifolds of a single pair type. *)

  type ('a, 'd) t =
    { normal : 'a
      (** [[n;slots;2]], the unit normal, pointing from the first shape of
          the pair towards the second. *)
    ; penetration : 'a
      (** [[n;slots]], the overlap in world units. It is positive when the
          shapes overlap and is not clamped at zero: the solver's bias
          applies a slop, not the manifold. *)
    ; point : 'a (** [[n;slots;2]], the contact point, world coordinates. *)
    ; active : 'a (** [[n;slots]], bool. Whether this slot touches. *)
    ; acc_normal : 'a (** [[n;slots]], the normal impulse the last step left here. *)
    ; acc_tangent : 'a
      (** [[n;slots]], the tangential impulse, along the normal rotated by
          a quarter turn. A Kinetix contact has one tangent, not two. *)
    ; restitution_target : 'a
      (** [[n;slots]], the normal velocity to restore, in world units per
          second: [min(restitution_a, restitution_b)] times the approach
          velocity measured before the solver ran. Zero on an inelastic
          contact. *)
    }
  [@@deriving ptree]

  (** The type for a manifold array whose numbers are ['s] on device ['d]. *)
  type ('s, 'd) m = ((float, 's, 'd) Nx.t, 'd) t

  (** [create dtype ~num ~slots] is [num] manifold slots at [dtype] on the
      host, none of them active and every impulse zero. *)
  val create : (float, 's) Nx.dtype -> num:int -> slots:int -> ('s, Nx.host) m

  val cast : (float, 's2) Nx.dtype -> ('s, 'd) m -> ('s2, 'd) m
  val place : 'e Nx.Placement.t -> ('s, 'd) m -> ('s, 'e) m

  (** [num_manifolds t] is [n], the number of pairs of this type. *)
  val num_manifolds : ('s, 'd) m -> int

  (** [num_slots t] is [slots]: [2] for a polygon pair, [1] otherwise. *)
  val num_slots : ('s, 'd) m -> int

  (** [ptree ()] describes a manifold array to the transformations: every array
      is a leaf, so a manifold array is a value a {!Rune.scan} can carry. *)
  val ptree : unit -> (('s, 'd) m, 'd) Nx.Ptree.t
end

type ('a, 'd) t =
  { polygon_polygon : ('a, 'd) Manifold.t
    (** [[rr;2;…]]. The pair list is {!Pairing.val-polygon_polygon}. *)
  ; circle_polygon : ('a, 'd) Manifold.t (** [[cr;1;…]]. *)
  ; circle_circle : ('a, 'd) Manifold.t (** [[cc;1;…]]. *)
  }
[@@deriving ptree]

(** The type for the three manifold arrays of a world. *)
type ('s, 'd) c = ((float, 's, 'd) Nx.t, 'd) t

(** [create dtype spec] is the three arrays of [spec], every slot inactive.
    The pair counts come from {!Spec.num_manifolds}. *)
val create : (float, 's) Nx.dtype -> Spec.t -> ('s, Nx.host) c

val cast : (float, 's2) Nx.dtype -> ('s, 'd) c -> ('s2, 'd) c
val place : 'e Nx.Placement.t -> ('s, 'd) c -> ('s, 'e) c

(** [map f t] is [t] with [f] applied to each of the three arrays. It is the
    shape of every per-set stage — warm starting, clipping the impulses, the
    final write-back — so that those stages are written once. *)
val map : (('s, 'd) Manifold.m -> ('s, 'd) Manifold.m) -> ('s, 'd) c -> ('s, 'd) c

(** [num_active t] is how many manifold slots are active. It reads the flags on
    the host, so it is for validation, logging and tests. *)
val num_active : ('s, Nx.host) c -> int
