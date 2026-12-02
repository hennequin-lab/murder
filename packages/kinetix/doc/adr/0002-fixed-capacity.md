# 2. A world is fixed-capacity arrays with data masks

Status: accepted (design pass).

## Context

A Kinetix level has a number of polygons, circles, joints and thrusters that
is a property of the level. The obvious OCaml is a list of bodies, or an array
whose length is the level's.

Both are wrong for the same reason: the length would be a property of *data*,
and a traced program cannot be built from data. `Rune.jit` compiles one graph
per shape; `Rune.vmap` maps one program over a batch; a level whose array
lengths differ cannot share either.

## Decision

A world is four arrays of fixed length — `num_polygons`, `num_circles`,
`num_joints`, `num_thrusters` — plus `num_static_fixated` and `max_vertices`.
A level uses a prefix and marks the rest inactive with a 0/1 float flag. Every
stage masks by that flag; nothing filters, branches or resizes.

Three consequences are accepted deliberately:

1. The capacities are a property of the *world description* (`Spec.t`), read
   from the level file, and two worlds share a compiled program only if their
   capacities agree (`Step.shape_key`).
2. A level of one capacity can be run at a larger one — `Level_io.expand` —
   which is how the three level sets can be evaluated at one capacity. The
   expansion is not free: the unified shape index of a circle shifts by the
   change in `num_polygons`, so every joint, thruster and collision-matrix
   entry is renumbered.
3. Inactive slots still cost compute. The reference pays this too: its step is
   `num_polygons × num_circles` manifold tests whatever the level contains, and
   the preset that fits the level is what keeps it cheap.

## Alternatives

- **A tree of bodies, MuJoCo style.** Rejected with ADR 1; also unnecessary
  here, because a Kinetix world has no kinematic tree — a joint is a pairwise
  constraint, not a parent link.
- **Ragged arrays plus `Rune.pad`.** Every stage would carry a mask anyway, and
  a padded axis is a capacity with extra steps.
