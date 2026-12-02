# 1. A purpose-built 2-D engine, not MuJoCo's

Status: accepted (design pass).

## Context

Kinetix's environments are 2-D rigid bodies: polygons and circles, pinned and
motored joints, thrusters, closed-form contacts, a Gauss-Seidel impulse solver,
and a restitution target frozen when the manifold is built. The repository
already has `mjc`, a MuJoCo-compatible 3-D engine with soft constraints, a mass
matrix, a factored solve, cones and a compiled step.

The temptation is to express a Kinetix level as a MuJoCo model — bodies locked
to a plane, hinge joints about `z`, boxes and spheres — and step it with `mjc`.
That would reuse a large, tested engine and skip most of this package's work.

## Decision

Write the 2-D engine, and take nothing from `mjc` — not its dynamics, not its
solver, not its viewer. `kinetix` depends on `base`, `nx`, `rune` and
`ppx_ptree` only; the window links `raylib` directly.

`mjc`'s *patterns* were read and are followed (fixed buffers with host
structure and tensor parameters, `ptree` records, a compiled step with a shape
key, a plan/notes/ADR document set), but a pattern is not a dependency, and
there is no import edge in either direction.

## Why

The two engines compute different things, and the difference is observable:

| | Kinetix / Jax2D | MuJoCo (and `mjc`) |
| --- | --- | --- |
| Constraint | impulse rows solved at the velocity level | soft constraint force from `solref`/`solimp` |
| Penetration | Baumgarte velocity bias, no position projection for contacts | impedance-scaled force with its own reference acceleration |
| Friction | one tangent, clamped to `± μ × normal impulse` | a cone (pyramidal or elliptic) in one or two tangents |
| Bodies | a flat bag of arrays, no tree | a tree with a mass matrix and subtrees |
| Motoring | an impulse applied once per step before the solver | an actuator with a gain/bias model |
| Restitution | `min` of the two, applied against a frozen target | `solref`-shaped, no restitution target |

A stack of boxes settles differently, a bouncy body bounces differently, and a
motored joint tracks differently. "Implement Kinetix" means reproducing the
first column, and a level that steps in the second is a different environment
with the same name. The evaluation numbers of the reference's agents would not
transfer to it.

There is a second reason. The 2-D engine is small: nine modules, and the parts
that are hard in MuJoCo (convex mesh collision, tendon wrapping, the MJCF
compiler, islands) do not exist. What is left is the interesting, testable
part, and it fits the fixed-capacity tensor style the environments need.

## Cost

About 3–5k lines of library OCaml and a comparable test suite, spread over six
of the eight milestones in `doc/plan.md`. The alternative was a level compiler
into `mjcb` — a few hundred lines — plus the permanent risk that a physics
difference is mistaken for a level difference.

The second cost is the renderer: `mjc`'s viewer is a 3-D scene graph over
`geom.viz`, and a Kinetix picture is not. Since photographs of pixels are on the
training path, the renderer has to be written for it anyway; ADR 4 records that
decision.
