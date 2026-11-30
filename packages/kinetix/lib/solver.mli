(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The constraint solver: sequential impulses over joints and contacts.

    The problem is the one every impulse-based engine solves. Each row is a
    scalar constraint [J v = b] whose impulse [λ] must be non-negative for a
    contact and free for a joint; solving all rows at once is a quadratic
    program, and solving them one at a time in a fixed order until the budget
    runs out is Gauss-Seidel. Kinetix does the latter, ten times a step, and
    the order is part of its behaviour.

    Two corrections ride on the velocity rows rather than being projected into
    the positions:

    - **velocity bias** — a contact's penetration adds
      [baumgarte_collision × (penetration − slop) / dt] to the target normal
      velocity, so a penetration is pushed out over the coming steps;
    - **position correction** — a joint's position error is turned into a
      velocity bias with [baumgarte_joint_p], and because the joints are solved
      inside the sweep, a pin's error is corrected once per sweep. That
      asymmetry — contacts biased, joints projected — is Kinetix's, and it is
      why a stack of boxes settles while a chain does not stretch.

    {b What a sweep does.} Joints first, in slot order, one at a time: a joint
    is a gather-and-scatter over two bodies, and its accumulated impulse is
    updated in place so the next sweep starts from it. Then the contacts, in
    three batched stages — polygon pairs (both manifolds), circle-polygon
    pairs, circle-circle pairs — where each stage is a stack of
    {!Spec.solver_batch}-pair slices and the *pairs inside a slice are solved
    together* rather than one after another. That is a Jacobi step inside a
    Gauss-Seidel sweep: it is what makes a step one traced program instead of a
    Python-sized loop, and it is why {!Spec.solver_batch} changes the numbers.

    {b What it does not do.} There is no position projection for contacts
    beyond the bias, no restitution row (the target is a velocity bias, added
    once), and no friction cone: a contact's tangent impulse is clamped to
    [± (friction × normal impulse)] as a scalar, which is a pyramid with a
    square cross-section.

    {b Differentiation.} The sweep is straight-line tensor arithmetic, so
    {!Rune.grad} runs through it; the branches — a clamp that bites, a row that
    is inactive — are frozen wherever the forward pass left them, which is the
    usual subgradient of a projection. A caller that wants the derivative of a
    *converged* solve, or that wants the friction coupling to be implicit
    rather than a clamp on an accumulator, wants a block solver; see
    [doc/plan.md] §M8.

    This is offered because it costs nothing, not because the port owes it:
    Kinetix's own step wraps the state in `jax.lax.stop_gradient`, and no
    experiment in the reference differentiates a transition. The subgradient
    is therefore a tool of ours, with the accuracy [`doc/plan.md`] §M8 asks it
    to state. *)

(** [warm_start ~pairing t] applies the impulses the previous step accumulated: twice
    the polygon-pair impulse, then the circle-polygon and circle-circle
    impulses, then the joints'. Applying them before the first sweep is what
    makes the iteration converge in ten instead of forty.

    The order is Jax2D's, and it is not the order the solver sweeps in: the
    contact accumulators are applied before the joints'. A world that switches
    warm starting off is the same world with this function the identity, which
    is what {!Step.config} selects. *)
val warm_start : pairing:Pairing.t -> ('s, 'd) State.s -> ('s, 'd) State.s

(** [joints physics t] is one sequential pass over the joint array, in slot
    order. A pass does three things per active joint, in this order: solve the
    linear row that holds the two attach points together (velocity bias from
    the positional error, [joint_stiffness] scaling, accumulated impulse
    updated), then solve the angular row — a limit if the joint has one and is
    outside it, a fixed angle if it is fixed — then refresh the joint's cached
    world position.

    It is exposed so that a test can solve one joint and read the impulse,
    rather than inferring it from a trajectory. *)
val joints : ('s, 'd) Params.physics -> ('s, 'd) State.s -> ('s, 'd) State.s

(** [contacts ~pairing ~batch physics t] is one batched pass over the three pair types, in the
    order {!Pairing} lists them. Each manifold is solved as: tangential impulse
    from the relative velocity measured *after* this sweep's normal impulse,
    clamped to [± friction × normal impulse]; then the normal impulse, with the
    restitution target as a velocity bias and clamped at zero; then a
    penetration bias that is one-sided.

    It is exposed for the same reason as {!joints}. *)
val contacts
  :  pairing:Pairing.t
  -> batch:int
  -> ('s, 'd) Params.physics
  -> ('s, 'd) State.s
  -> ('s, 'd) State.s

(** [iterate ~iterations ~pairing ~batch physics t] is [iterations] sweeps of {!joints} then
    {!contacts}, which is the body of a step's solve. The count is a host
    integer: it bounds an unrolled program, so a batch shares it. Kinetix uses
    {!Spec.solver_iterations}. [batch] is {!Spec.solver_batch}, and [pairing] is
    the world's candidate pairs: both are structural, so a caller passes them
    rather than reading them out of a state. *)
val iterate
  :  iterations:int
  -> pairing:Pairing.t
  -> batch:int
  -> ('s, 'd) Params.physics
  -> ('s, 'd) State.s
  -> ('s, 'd) State.s

(** [apply_impulses ~pairing t] rewrites the bodies' velocities from the accumulated
    impulses, exactly once, at the end of the solve.

    The sweep works on velocities directly, so this is only needed by a caller
    that accumulates into the manifold records without touching the bodies —
    the block-solver path of [doc/plan.md] §M8 and a replay of a recorded
    solve. A step does not call it: the sequential sweep has already applied
    everything. *)
val apply_impulses : pairing:Pairing.t -> ('s, 'd) State.s -> ('s, 'd) State.s
