(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Collision detection: one manifold per candidate pair, per step.

    Kinetix is a 2-D engine with closed-form contact geometry, so there is no
    broadphase: every candidate pair of {!Pairing} is tested every step and the
    test costs a handful of tensor operations. What the test writes is the
    *geometry* of the manifold — normal, penetration, point — and a flag; the
    impulses the slot carried from the last step are kept, and the restitution
    target is re-derived from the velocity the pair has now.

    The three pair types are three functions, because the geometry differs:

    - **circle-circle** is centre distance against the sum of the radii: one
      manifold, normal along the centre line;
    - **circle-polygon** clamps the circle's centre into the polygon's
      half-planes and compares against the radius: one manifold;
    - **polygon-polygon** is the separating-axis test to find the axis of least
      penetration, then a reference face and a clip of the incident face
      against it: two manifolds, because an edge resting on an edge needs two
      points to resist rotation.

    The conventions are load-bearing and are the ones Jax2D uses: the normal
    points from the first shape of the pair to the second, penetration is
    positive when the shapes overlap, and a polygon's vertices are clockwise
    with the first one top-left. A level's vertices come from a file written by
    the Kinetix editor, so the convention is not negotiable.

    {b Not differentiable.} Which manifold of a pair wins, and whether a slot
    is active at all, are branches on data. A gradient through a step is the
    gradient of the smooth part with the branch decisions frozen, which is what
    {!Solver} documents; a manifold that flips between two steps makes the
    one-step gradient wrong, and no amount of care in this module changes that. *)

(** [manifolds pairing t] is [t] with every manifold slot rewritten from the
    current poses: [normal], [penetration], [point], [active] and
    [restitution_target] come from this instant, and [acc_normal] and
    [acc_tangent] are carried over from the slot's previous contents, which is
    what warm starting then applies.

    A slot is active when all of these hold: both shapes are active; their
    [collision_mode]s allow it ([2] collides with anything, [1] with [1] and
    [2], [0] only with [2]); {!State.collision_matrix} allows it; and the
    geometry overlaps by more than nothing. Jax2D writes the flag, not a
    filtered list, so a step's cost does not depend on how many bodies touch.

    [restitution_target] is [min (restitution_a) (restitution_b)] times the
    normal velocity of the contact *before* the solver runs anything, i.e. after
    gravity, the motors and the thrusters of this step have been applied. That
    ordering is why the reference implementation warns that a restitution of
    one adds energy: the approach velocity already contains one step of
    gravity. *)
val manifolds : Pairing.t -> ('s, 'd) State.s -> ('s, 'd) State.s

(** [contacts pairing t] is the number of active manifolds, as a 0-d tensor. It
    exists for logging, for a curriculum that scores a level by how much
    touches, and for tests; a step never reads it. *)
val contacts : Pairing.t -> ('s, 'd) State.s -> (float, 's, 'd) Nx.t

(** [should_collide mode_a mode_b] is the mode filter on its own, as a boolean
    tensor: [mode_a = 2 \/ mode_b = 2 \/ mode_a * mode_b > 0]. It is exposed
    because a generator that places a decoration needs the same rule the engine
    uses, and because a test can state it without building a world. *)
val should_collide : (float, 's, 'd) Nx.t -> (float, 's, 'd) Nx.t -> (float, 's, 'd) Nx.t
