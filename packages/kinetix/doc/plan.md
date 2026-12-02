# kinetix — execution plan and handoff

Status: **M1–M8 are implemented and green.** M8's scans landed (§M8), the
compiled step costs 0.74–0.91 ms at `l` and compiles in 0.27 s (was 43–46 s), the
compiled renderer 0.84–0.89 ms, and the ratio gate §3a states is met at 0.93–1.20
against 1.5. Two items of M8's work order are deliberately not done and §M8 says
why: `Step.replay` as a scan has no shape-preserving leaf map to unstack its
result, and `Env.window` does not need one at `frame_skip = 2`.

Every public value has an implementation — no `Todo.stub` remains in the
package — `./dev check` is clean, and `@packages/kinetix/runtest` is 78 tests
over 16 suites. The two acceptance tables that were missing (M2's contact
geometry and M5's stills) are now tests, and the raylib window and the munin
entry point have their entry points.

**The throughput target is met, on the GPU and only there.** §3a asks for
≥ 10⁴ step-worlds/s with images, batched. One CPU core gives 1 357; the Radeon
AI PRO R9700 in this machine gives **11 710 at 256 lanes**, where it crosses over
at 64 and is 8.7× the host's rate at 256. The path is `bench/device.ml`: the
step, the frame and the parameters are one `Rune.vmap` over one compiled
program, with the parameters passed as arguments rather than closed over. On the
host the same target is unreachable and always will be — `tolk`'s CPU backend is
a single-threaded C program — so a training loop that wants it is a training
loop that batches on the device. §3a and §M8 have the tables.

`doc/log.md` has the milestone numbers and the deviations worth reading before the
next pass: the `env_params` float32 round trip, the host-side sampler, the entity
observation's missing per-node gravity, the render/step ratio the compiled path
exposed (now closed), and the renderer's separability.

**A differentiable path is now wanted** — for SOFO-based training of RNN
policies — which reverses §8's answer on gradients. It is not built. §M9 is the
milestone and [`doc/differentiable.md`](doc/differentiable.md) is its hand-off:
what already differentiates, the one hard blocker (a NaN derivative in
`Vec2.normalize` at zero, which every world at rest hits on its first sweep),
the risk list, and the work order with a gate per stage. **Read that note before
touching the solver**, and read §8's row on gradients for what it reverses.

This file is the plan *and* the handoff note. A cold session should need nothing
else.

---

## 0. Start here

**Read, in this order.** §1 (what is being built and what is not) → §2 (the
design in one page, including the three rules the code obeys) → §3 and §3a (no
dependencies, and the pixel budget, which is the requirement everything else
fits) → the milestone you are on.

**Then work, in this order.** M1 (the level file), then M5 (the pixel path),
then M2 → M3 → M4 → M6 → M7, then M8. M5 comes second although it is numbered
fifth: the pixel budget is a constraint on the engine, not a feature added after
it, and a slow renderer discovered at the end is a redesign.

**For the milestone you pick**, read its note in `doc/notes/` at the file it
describes, open the `.mli` of the module you are implementing — the doc comment
*is* the spec — and keep `lib/*.mli` and the implementation in step as you go.
Delete each `Todo.stub` line you replace; a milestone is not done while one of
its values still raises.

**The gate is `./dev check`**, plus `dune build @packages/kinetix/runtest` while
you iterate. Tests mirror `lib/`, `windtrap`'s `run` returns an `int` (so end
with `ignore @@ run "name" [...]`), and a float assertion states its tolerance.

**Three things that will get a change rejected** even though they look
reasonable: a host value read out of a tensor (it goes in `Spec` or
`Step.config`); a `List.filter`, a dynamic shape or an `if` on data inside a
stage (mask with the 0/1 flags instead); and a second, host-side renderer for
training (ADR 4). §7 is the full list.

---

## 1. What is being built

[Kinetix](https://github.com/FlairOx/Kinetix) is a 2-D rigid-body world and an
environment family for it: 74 handmade levels plus two procedural
distributions, three action encodings, five observation encodings, one reward,
a pixel renderer, and a small set of evaluation numbers. Its engine is a
separate repository, [Jax2D](https://github.com/MichaelTMatthews/Jax2D), which
is an impulse-based engine with closed-form 2-D contact manifolds, a
Gauss-Seidel solver, motors and thrusters.

In scope: the level format, the engine, the environments, the visualiser and
the evaluation metrics.

Out of scope, by instruction: every RL algorithm. That includes PPO, SFL, PLR,
ACCEL, the transformer and MLP policies, the behaviour-cloning data loader and
the curriculum. §6 says what that means for the code that touches them.

No Python: not at build time, not at run time, and not for a fixture. The level
files are read by `Level_io`'s own parser. This is why the reference's
`flax`-serialised JSON is read rather than regenerated, and why the parity
fixtures of M2 are optional rather than a gate.

## 2. The design in one page

```
            a level file                a level's parameters
                 │                              │
          Level_io.read                   Params.default
                 └──────────► Level.t ◄────────┘
                                 │  spec : Spec.t   (capacities: host ints)
                                 │  params : Params.p (numbers: tensors)
                                 │  state : State.s
                                 ▼
   Action.space ──► Action.process ──► Action.c ──► Step.run ──► State.s
                                                        │  (Pairing, Solver)
                                                        ▼
                              Reward.◄─────────────── State.s ───────►► Pixel.render
                                                                          │ [h;w;3]
                                                                          ▼
                                                                   Observation.get
                                                                          │
                                                                          ▼
                                                                       Env.step
```

The right-hand branch is the one this design spends its effort on: an image per
step, produced on the device, feeding both the observation and — through
`kinetix_render.Png` or `Window` — whatever a human looks at.

| Module | Owns | Implementation state |
| --- | --- | --- |
| `Spec` | capacities, presets, derived counts, validation | **done** |
| `Params` | the numbers a step reads, as a `ptree` | **done** (defaults, cast, place, validate, pp) |
| `Palette` | role and binding colours, one source of truth | **done** |
| `Pairing` | candidate pairs and batch counts | **done** |
| `Body`, `Joint`, `Thruster`, `Contact` | the per-kind arrays and their shapes | records and `create` done; the helpers that read them are stubs |
| `State` | the world at one instant, plus the task layer | record, `create`, `cast`, `place` done |
| `Collision` | manifolds for the three pair types | stubs |
| `Solver` | warm start, joint and contact sweeps, iteration | stubs |
| `Step` | one step, compiled step, replay | config and shape key done; step stubs |
| `Action` | the three encodings and their mapping to `control` | kinds and spaces done |
| `Observation` | the five encodings | kinds and `Entity` record done |
| `Pixel` | **the renderer**: the tensor rasteriser, its camera, its cost model | camera and `cost` done |
| `Reward` | sparse, distance, dense | record only |
| `Env` | the episode loop, auto-reset, reset functions | record and `Reset` done |
| `Level` | a world plus its parameters, and the builders | record and `create` done |
| `Level_io` | the reference's JSON encoding | stubs |
| `Sample` | the `kinetic` and `locomotion` distributions | config done |
| `Suite` | the level sets and their names | **done** (names and capacities) |
| `kinetix_render.Png` | a dependency-free PNG encoder (stored-deflate, no interlacing) | **done** |
| `kinetix_render.Overlay`, `Window` | debug marks, and a raylib window that blits the raster and draws them | overlay shape done; both stub |
| `kinetix_eval.Metrics`, `Evaluate` | episodes as numbers, the evaluation loop | `Metrics` **done** |

Four structural decisions run through every file. They are ADRs 1–4 and they
are not up for renegotiation in a milestone.

1. **Fixed capacity, data masks.** A world is arrays of `num_polygons`,
   `num_circles`, `num_joints` and `num_thrusters` slots; a level uses a prefix
   and marks the rest inactive with a 0/1 float. Every stage masks; nothing
   branches on data. This is what makes a step one traced program and a batch
   of worlds one tensor.
2. **Structure versus parameters.** Host integers that size a program
   (`Spec.t`, `Step.config`) are separated from tensors that a program reads
   (`Params.p`). A function that needs a host value takes the config, never a
   tensor. `Step.shape_key` names the equivalence class of compiled programs.
3. **Payload and device polymorphism.** A record of numbers is
   `('a, 'd) t`; the instantiated alias is `('s, 'd) x = ((float,'s,'d) Nx.t,
   'd) t`. Indices, counters and modes are `'d Nx.int32_t` fixed arrays; flags
   are 0/1 floats (they survive a `cast`, an int cannot). `cast` and `place` are
   the only two functions that know about dtype and device.

A fourth convention is not an ADR because it is the reference's, not a choice:
**the vertex order is clockwise with the first vertex top-left, the manifold
normal points from the pair's first shape to its second, and penetration is
positive on overlap**. Contact geometry that disagrees with this is a bug in
this package, not a convention.

## 3. Dependencies: none beyond the numerical core, and why

The package depends on `base`, `nx`, `rune` and `ppx_ptree`, plus `raylib` for
the window. It deliberately takes **nothing** from `geom`, `hugin` or `mjc`,
and that is a decision about where the time goes rather than a preference.

`raylib` is the one graphics dependency, it is approved (operator, design
pass), and it is confined to `kinetix_render.Window`: the library that draws a
training observation, `kinetix`, does not link it, so nothing on the pixel path
depends on a display, a GL context or a window system. A headless machine
builds and trains with `kinetix` and `kinetix_eval`; only the viewer needs the
binding.

**Why not `geom` + `geom.viz` for drawing.** They are excellent at what they
are for: a 3-D scene graph, a PGA camera, the painter's algorithm, and vector
output for a paper. Every one of those properties is the wrong shape here. A
pixel-trained policy needs an image per world per step for a batch of hundreds,
and a painter's algorithm over host-side primitives with a Hugin backend per
frame costs tens of milliseconds and a host round trip per image. The
measurement that matters is *pixels per step-world*, and the only way to win it
is to composite the world on the device with elementwise kernels. `hugin` then
never appears, because the rasteriser produces the numbers a plot would have
produced.

**Why not `mjc`.** It is a different engine: MuJoCo's soft-constraint dynamics
over a body tree with a mass matrix and a factored solve, against Kinetix's
impulse rows over a flat bag of bodies with closed-form manifolds, one tangent
per contact, and a restitution target frozen at manifold time. That argument is
ADR 1 and it has not changed. What has changed is that we no longer borrow its
*scaffolding* either: `Mjc.Solver.solve_rows` is out (§8, the block solver) and
its viewer's backend is replaced by raylib used directly on our own raster.
`mjc`'s patterns were still worth reading — fixed buffers with host structure
and tensor parameters, `ptree` records, a compiled step with a shape key — and
this package is built the same way, but that is a design inheritance, not a
dependency, and nothing here imports it.

**What we do take from the reference.** The level format, the task family,
the action and observation encodings, the reward, and the level corpus. Those
are the things a policy trained here should mean the same as one trained there.

## 3a. The pixel budget

Rendering is on the training loop's critical path, so it gets a number and a
gate rather than a good intention:

| Quantity | Defaults | Where it comes from |
| --- | --- | --- |
| grid | 125 × 125 | `Spec.screen / downscale`, a constant per capacity |
| shapes | 3 + `num_shapes` (19 at `l`) | `Pixel.cost` |
| work per frame | ~300 k shape-pixel coverage tests | pixels × shapes |
| aimed cost | ≤ 1.5 × the physics step at `l` | M5's gate, measured in `bench/` |
| measured cost | 0.93–1.20 × the compiled step at `l` | `bench/jit.ml`, M8 |
| aimed throughput | ≥ 10⁴ step-worlds/s with images, batched | M8's gate |
| measured throughput | **1 357/s** on one core, **11 710/s** on the GPU at 256 lanes | `bench/batch.ml`, `bench/device.ml` |

Three consequences are designed in, not discovered later:

1. **The grid never changes per step.** No dynamic shapes, no per-world
   resolution: a batch of worlds renders in one kernel because they share a
   `Spec`. A figure that wants 500 × 500 uses `downscale = 1`, which is the same
   code at a 16× larger grid.
2. **No host round trip in the training path.** `Pixel.render` returns a device
   tensor and `Observation.get` hands it straight back. A PNG is written only
   by a tool or a viewer, i.e. when a human asked for one.
3. **One renderer, one semantics.** A still, a window frame and a training
   observation are the same function; ADR 4 records the consequence, which is
   that the window blits the raster and overlays debug marks on top rather than
   drawing the world a second way.

## 4. Where the reference's behaviour is written down

`doc/notes/` is a line-by-line specification of the reference, derived from its
source. It is the authority for this port, and it is meant to be read *at* the
file it describes:

| Note | Covers |
| --- | --- |
| `01-jax2d-physics.md` | world layout, mass derivation, pair lists, collision matrix, the three manifold algorithms, joints and motors, thrusters, the solver, the exact step order, and the branchy behaviour a port must reproduce |
| `02-kinetix-env.md` | `EnvState`/`EnvParams`/`StaticEnvParams`, the episode loop, reward and distance, the three action encodings, the five observation layouts, `create_empty_env`, wrappers |
| `03-kinetix-render.md` | the camera (origin at the corner, integer pixels per unit, `[x][y][channel]` ordering), the draw order, the colour tables, the texture atlas decoded bit by bit, the primitives, the inverse renderer, the symbolic encoders |
| `04-levels-eval.md` | the file format (`flax` JSON: index-keyed objects everywhere), the read/write rules and what a read normalises, `expand_env_state`, the level sets and their names, the two samplers with their exact RNG threading, the metrics |

Two quirks in those notes are load-bearing and easy to lose, so they are also
in the interfaces: the pixel image is indexed `[x][y][channel]` (`Pixel.render`
documents the transpose an image viewer wants), and world `(0,0)` is the
image's *corner* (`Pixel.world_to_pixel`).

## 5. Milestones

Each milestone has a goal, the work, an acceptance test that fails today, a
demo, and a size for one experienced person working full time. A milestone is
done when its acceptance passes in `./dev check`, its demo runs, and its entry
is added to `doc/log.md` — which does not exist yet; create it with M1.

Sizes: `S` ≈ 1–2 days, `M` ≈ 3–5, `L` ≈ 1–2 weeks.

### M0 — the design skeleton (done)

Interfaces, `Spec`/`Params`/`State`/`Body`/`Joint`/`Thruster`/`Contact`
records and constructors, `Pairing`, `Palette`, `Suite`'s name tables, the
level corpus, the notes, this plan. Acceptance: `@check` green, `runtest`
green, `litany` clean, and every `.mli` value documented.

### M1 — the level file (M)

**Goal.** `Level_io.read` reads all 74 shipped files into `Level.t`s that
`Level.validate` accepts, and `write_string ∘ read` is byte-identical to the
file for a level the corpus contains.

**Work.** A JSON reader and writer (`lib/json.ml`, ~250 lines, no dependency:
the format is arrays-as-objects and numbers, and a general JSON library would
be a dependency for one file format). `Level_io.read/write/expand`. The
`Level.validate` mass check against `State.recompute_mass`, which forces
`Body.mass_properties` (the triangle fan) and `State.recompute_mass` to land
here too. `Level.create` grows its fixture.

**Acceptance.** Loop over `data/levels/{s,m,l}/*.json`: every file reads; the
round trip is byte-identical; `validate` is `Ok`; the stored `inverse_mass` and
`inverse_inertia` agree with the recomputed ones to `1e-6` relative. Level
counts are 10/24/40 and their capacities are `Spec.small/medium/large`.

**Demo.** `dune exec packages/kinetix/tools/kinetix_level.exe -- data/levels/l/h4_cartpole.json`
prints the capacity, the active counts and the roles.

**Gate.** If the round trip cannot be made byte-identical, the difference has
to be *named*. Three are already known and are deliberate (the collision
matrix, the highlight flags and the three static parameters are normalised on
read); anything else is a bug in the reader, not a licence to write a new
format.

### M2 — manifolds (M)

**Goal.** `Collision.manifolds` fills the three arrays with the reference's
geometry.

**Work.** `lib/collision.ml`: circle-circle, circle-polygon (clamped centre),
polygon-polygon (SAT for the axis of least penetration, reference and incident
faces, clipping, two manifolds), the mode and matrix masks, and the restitution
target from the pre-solve velocity.

**Acceptance.** A table of hand-built pairs whose geometry is known in closed
form: a circle on a circle at a given overlap, a circle inside a corner, two
axis-aligned rectangles overlapping by `d` (two manifolds, normals `±y`,
penetration `d`), a rotated rectangle on an axis-aligned one, a triangle
against a rectangle (`n_vertices = 3` masking). Each checks normal, penetration
and point to `1e-6`. Plus invariants over random poses: unit normals, a normal
that points from the first shape to the second (both ways for `cr`), inactive
slots never contribute, and a pair masked by the collision matrix has a zero
active flag.

**Demo.** `tools/kinetix_level.exe --contacts` prints the active manifolds of a
level in a settled pose.

**Gate.** Polygon-polygon is the piece with real risk: the reference clips in
"reference space" and the two manifolds come out of one clip with a different
selection rule per slot. If the port cannot match it, the fallback is a
one-manifold (deepest-point) approximation, which is *not* Kinetix — it changes
every contact behaviour — so it would need a decision from the operator, not a
silent substitution.

### M3 — the solver and the step (M)

**Goal.** `Step.run` steps a level: gravity, motors, thrusters, manifolds,
warm start, the sweeps, integration, clipping, caches.

**Work.** `lib/solver.ml` (joint linear and angular rows, limits, fixed
angles, the contact sweep with the tangent-then-normal order and the
Baumgarte biases, the batched slice order), `lib/step.ml`, `State.clip`,
`State.refresh_caches`, `State.select_pose`.

**Acceptance.** Physical laws on tiny worlds, each with a stated tolerance: a
ball dropped on the floor comes to rest with penetration `≤ slop + dt·v`; a
free body under gravity matches `½gt²` to `1e-4` over 100 steps; a pendulum
conserves energy to `1e-3` over a second with no damping; two equal bodies with
opposite velocities exchange momentum exactly through a frictionless contact; a
stack of three boxes does not sink more than `3·slop` and stays ordered; a
motored joint reaches its target angular velocity within `motor_power`'s budget;
a thruster lifts a body by `power·base_thruster_power·dt/m` to `1e-6`.

**Demo.** `tools/kinetix_level.exe --step 100 --frames out/` steps a level and
writes one PNG per step; it is `Step.run` in a loop and `Png.save_raster`, so it
works before M5 lands and becomes the reference figure once it does.

**Gate.** If the stack sinks without bound or the pendulum gains energy, stop:
the bug is in the impulse sign convention or in the batched sweep order, not in
a constant. Print the manifold normals of the offending pair before changing a
coefficient.

### M4 — the environment (M)

**Goal.** `Env.step`/`Env.reset` with the reference's episode semantics, and a
`vmap` batch.

**Work.** `Env`, `Reward`, `Action.process` (three encodings), the four
symbolic observations (`Observation.get`), `Action.valid_mask`.

**Acceptance.** The episode loop's quirks, each a separate test: `frame_skip`
steps per environment step; the reward is the first terminating substep's, not
the sum; `done` at `max_timesteps`; a NaN anywhere ends the episode; auto-reset
returns the *next* episode's observation while the reward and the flag describe
the one that ended; the dense term is added once per step and is zero on the
first; the observation shapes are the ones `Observation.shape` states, for
every kind and every preset. A batch: `Rune.vmap` over eight worlds and eight
keys gives the same numbers as eight separate runs.

**Demo.** `dune exec packages/kinetix/test/test_env.exe` style suites, plus
`tools/kinetix_level.exe --play 200 --policy random` printing return, length and
solve rate.

### M5 — the pixel path (L)

**Goal.** `Pixel.render` draws a world on the device, fast enough to be inside
the training loop, and everything a human looks at is the same function.

This milestone is the one the whole design is arranged around, so it comes
before the samplers and before evaluation, and its acceptance is a throughput
number rather than a picture being right.

**Work.**

1. `Pixel.render`: the pixel grid as a constant of the capacity, world
   coordinates per pixel, one coverage evaluation per shape (a convex polygon's
   half-plane product; a circle's distance; the joint dot and the thruster
   triangle), `where`-composited in draw order, optional one-pixel
   anti-aliasing. No dynamic shapes, no host reads, no allocation per shape.
2. `Pixel.cost` and `bench/pixel.ml`: the cost model, and a measurement of
   `render` alone, of `Step.run + render`, and of both under `vmap` at 1, 8, 64
   and 512 worlds.
3. `kinetix_render.Png`: the encoder (already written), plus the transpose and
   flip from `[x;y;c]` to rows, checked against a known-good file.
4. `kinetix_render.Window`: raylib, one texture upload per frame of
   `Pixel.render`'s output, `Overlay` marks drawn with raylib's own lines and
   circles, the key table, and the history ring for the step-back.
5. A `kinetix-render` tool: a level and a number of steps to PNG files, so a
   figure is one command. **Done, in `tools/`**: `kinetix_level --still PATH`
   for one frame and `--step N --frames DIR` for a sequence. The still is what
   the golden fixtures are made with, and `tools/kinetix_view` is the viewer
   (`Window.open_` then `Window.run`) so that the raylib path has a `main`.

**Acceptance.**

- *Semantics*: a still of a shipped level follows the reference's drawing rules
  as `doc/notes/03` states them — the draw order, the colour table, the floor
  from slot 0 with its rotation ignored, walls and ceiling absent, the
  `[x][y][c]` axis order, the sample point at the integer pixel index. A body
  moved by one world unit appears moved by exactly `pixels_per_unit` pixels, and
  the mapping is checked in both directions (`world_to_pixel ∘ pixel_to_world`).
  A golden PNG per level set, regenerated by the tool.
- *Cost*: at the `l` capacity and 125 × 125, `render` costs at most 1.5 × a
  `Step.run` on the same world, measured warm; the batched path at 64 worlds
  costs at most 1.2 × the per-world cost of one, i.e. the batch actually
  amortises; and a `jit`-compiled `step + render` does not fall back to a host
  transfer (stated as the absence of a `to_array` in the compiled program, and
  as the measurement not moving when the device is a GPU).
- *Stability of the observation*: a body creeping by a hundredth of a pixel a
  step produces an image whose difference from the previous step is bounded by
  the pixels it crossed, with anti-aliasing on — the property that makes a pixel
  observation learnable rather than a step function of position.

**Gate.** If `render` cannot be held under 1.5 × the physics step at 125 × 125,
the fallback order is: (i) drop the joint and thruster glyphs from the pixel
observation (they are the smallest bodies and the least informative), (ii)
render at 96 × 96 and let the policy see a smaller image, (iii) revisit the
capacity (`l`'s 19 shapes on a 15 625-pixel grid is 300 k evaluations; a smaller
`downscale` is a bigger grid, not a cheaper one). What must not happen is a
second renderer, host-side, used "temporarily" for training: that is the
decision this milestone exists to make.

### M6 — the distributions (M)

**Goal.** `Sample.sample` draws the paper's random levels and the locomotion
morphologies.

**Work.** `lib/sample.ml`: the proposal filter, `add_shape`,
`add_connected_shape`, the role assignment, the floor colour draw, the thruster
fill, the permutation; then the locomotion builder.

**Acceptance.** Invariants on 1000 draws per capacity: exactly four fixated
fixtures; at most one agent and one goal; at least one controllable motor or
thruster; no shape spawning inside another by more than `slop` (the proposal
filter's purpose); every mass consistent with its density. Plus determinism:
the same key gives the same level, and a batch draw under `vmap` equals the
same keys drawn one at a time.

**Deferred.** The curriculum's mutators (`ued/mutators.py`), `make_mutate_env`,
the level filter and the ACCEL "start from empty" distribution are the UED
machinery behind PLR and ACCEL. They are curriculum, not environment, and they
come back with the training code. `Sample.propose` is the primitive they need,
so they can be added without touching this module's interface.

### M7 — evaluation (M)

**Goal.** A number a report can quote.

**Work.** `Evaluate.run`, the CLI (`eval/bin/kinetix_eval.ml`), the munin
entry point, and `Suite.load`.

**Acceptance.** A scripted controller that solves a known level reports
`solve_rate = 1`; the random policy on `l` reports what a fixed seed reproduces
exactly; `mean_return` and `solve_rate` are the means over levels, not over
attempts; `solve_rate_best_of_k` recovers `solve_rate` at `k = 1`. A tracked run
writes `eval/*` keys and no others.

**Demo.** `dune exec -- kinetix-eval --suite s --policy random --attempts 20
--munin`, then `dune exec -- munin runs`.

### M8 — the scan and the batch (L)

**Where this stands, measured — M8 is done.** The scans are in. At
`l`/`h4_cartpole`, warm, this CPU, from `bench/jit.ml`, best of 50 short rounds:

| | eager | compiled, per call | compile |
| --- | --- | --- | --- |
| `Step.run` | 36–46 ms | **0.74–0.91 ms** | **0.27 s** (was 43–46 s) |
| `Pixel.render` | 6.8–13 ms | **0.84–0.89 ms** (was 1.94) | **0.02 s** |
| render / step | 0.15 | **0.93–1.20** (was 2.1–2.5) | |

At `m`/`arm_hard`: compile 0.25–0.33 s, step 0.40 ms, render 0.46 ms, ratio 1.14.
Both compile gates (5 s at `m`, 20 s at `l`) are met by an order of magnitude and
the ratio gate is met.

The batch, `bench/batch.ml`, one compiled program per row: at 64 worlds a
step-world costs **177 µs** and a step-world with an image **774 µs** — 0.24 and
0.37 of the single-world cost — and a 256-step rollout runs at **5533
step-worlds/s and 1222 images/s**. On one core §3a's 10⁴ step-worlds/s with
images is eight times away; on the GPU it is met at 256 lanes, which §8 records.

#### Work order

Do these one at a time, build, measure, and keep the eager `Step.step` — it is
the reference the agreement test compares against.

1. **`Solver.iterate` → `Rune.scan` over the sweeps. DONE.** `scan` needs at
   least one array in `xs`; the rows are a zero vector of the loop's length and
   the body ignores it. Carry: the state; the step returns `unit` outputs, so
   nothing is stacked. Took the `l` compile from 43–46 s to 5.1 s.
2. **`Solver.joints` → `Rune.scan` over the joint slots.** **DONE.** The carry
   is the *combined* bodies record and the joint record — `bodies` gained a
   `ptree`, and `Joint.ptree` was added — so `combine`/`split` are paid once per
   sweep instead of once per joint. `Nx.get [I j]`/`Nx.set [I j]` became a
   `take` with an `int64` index and a `scatter_rows` with an `int32` one; the
   order is `0..J-1`, which is Gauss-Seidel's. 5.1 s → 3.0 s.
3. **`Solver.sweep_pair` → `Rune.scan` over the contact batches. DONE.** The
   batch count is static and the lane contents are data, so the slice became
   `Nx.take ~axis:1` and the manifold became the carry
   (`Contact.Manifold.ptree` was added). The two polygon slots stay unrolled.
   3.0 s → 2.2 s.
4. **`Pixel.render` → scans** (polygons, then circles, then joints, then
   thrusters — four, not three: a joint and a thruster draw different geometry,
   and one scan over both would compute both per trip). **DONE, but the scans
   were not what closed the ratio**: they took the render from 1.94 ms to
   1.4 ms, and the rest came from making the per-pixel arithmetic separable —
   the half-plane in one pass, the disc in two, the mask an offset. §M8 of
   `doc/log.md` has the four changes and the measurement that found them. The
   floor stays outside the scan.
5. **`Step.replay` → the `Rune.scan` its doc already claims. NOT DONE, and the
   interface is the reason.** A scan stacks its outputs along a new leading
   axis and `Nx.Ptree`'s leaf map is shape-preserving (`walk_fixed` takes a
   `'v 's.`-polymorphic mapper), so a batched state cannot be unstacked into a
   `State.s array` without a hand-written slice of every leaf. `replay` keeps
   its host loop over the one compiled program and its doc now says so.
6. **`Env.window` → a scan over `frame_skip`. NOT NEEDED.** `frame_skip` is 2
   at every capacity, so the unrolled cost is one extra copy of a step whose
   graph is now one sweep. Nothing showed it.
7. **Only then the batch. DONE, on this CPU.** `bench/batch.ml` runs 1, 2, 4,
   8, 16, 32, 64, 128, 256 and 512 worlds under `Rune.vmap`, step and step +
   image, plus a 256-step rollout. The crossover is at two lanes and the plateau
   at 64. **Not done: the device.** `Nx.place` the state and the parameters and
   repeat the table on a GPU; a GPU changes run time, never compile time.

#### Acceptance

- **Agreement.** `test/test_compiled.ml` already exists and passes: 50 steps
  through `Step.run` and 50 through `Step.step` agree to `1e-5` relative on
  positions and velocities over a world with contacts. It is the oracle for
  every item below — the scans must change the graph and not the physics, so a
  failure there is a reordering bug and not a tolerance to loosen.
- **Batch agreement.** Eight lanes of the batched step and of the batched
  render equal eight separate runs — added to `test/test_compiled.ml`, because
  a lane map that saw the lane axis would batch *slots* instead of worlds.
- **Compile.** One compile at `m` under 5 s and at `l` under 20 s. Met:
  0.25–0.33 s and 0.27 s.
- **Ratio.** At `l`/125 x 125, compiled `render` at most 1.5 x compiled `step`.
  Met: 0.93–1.20.
- **Batch.** 64 worlds cost at most 1.2 x the per-world cost of one, per §M5.
  Met: 0.37 for step + image, 0.24 for the step.
- **Throughput.** A 256-step, 64-world `step + render` rollout compiles once and
  runs at a stated cost per step-world and image; the number goes in the README
  and in `doc/log.md`. Stated: **180.7 µs a step-world, 818.4 µs with an image —
  5533 step-worlds/s, 1222 images/s**, compiling in 13.9 s. That is §3a's
  ≥ 10⁴ target: met on the GPU at 256 lanes, out of reach on one core (§8).

#### Traps, in the order they will bite

- **Host indices are the reason for the unrolling, and the sites are these.** In `lib/solver.ml`: `at` and `indices` (line ~66, `Nx.get [ j ]`),
  `sweep_pair`'s `at_slot` (`Nx.slice [ A; I slot ]`) and its batch slice
  (`Nx.slice [ A; I s ]` on `grid`), and the three `Nx.set [ I j ]` writes in
  `joints` (`global_position`, `acc_impulse`, `acc_angular_impulse`). In
  `lib/pixel.ml`: `slot x k = Nx.get [ k ] x`, which a shape scan replaces with
  a gather. `grep -n "Nx.get \[\|Nx.set \[\|Nx.slice \[ Nx.A" lib/solver.ml
  lib/pixel.ml` finds them again after an edit.
- **`Rune.scan` wants at least one array** in its inputs; a dummy zero vector of
  the loop length is the idiom. Its carry must come back with the *same shapes*,
  which a state does — but a record built with `Nx.set` inside the body is a new
  value, so the field must be assigned, not mutated.
- **`Nx.scatter ~combine:Set` writes "last wins"** over repeated indices; a scan
  body writes one index, so there are none, but a batched variant
  (`~combine:Add` for velocities) must keep C order.
- **Do not reorder physics.** Contact batches run in the strided order the
  reference uses; a scan must preserve it. The order is behaviour.
- **Measure after each item**, because the compile time is dominated by whichever
  loop is still unrolled; the table in `doc/log.md` is the place to put it.
- **The eager path stays.** `Step.step` is the oracle for the agreement test and
  the fallback when a program cannot compile; do not delete it to "simplify".

What bit, now that they have all been walked: `Nx.get` takes a list of `int` and
`Nx.set` takes index descriptors, so the two halves of a slot read are written
differently. `Nx.take` wants an `int64` index and `Vec2.scatter_rows` an `int32`
one, so a scan trip's index is an `int64` cast at the scatter. A carry must come
back with the shapes it was given, and `solve_joint`'s angular row divides by a
`[1;1]` effective mass — that trailing axis had to be folded back in the
function, not at the write. And `Nx.Ptree` offers no shape-changing leaf map,
which is the whole of item 5's problem.

**Not a Kinetix feature.** The reference is written in JAX, so its transition
*can* be differentiated, but nothing in it does: `KinetixEnv.step` wraps the
observation and the entire `EnvState` in `jax.lax.stop_gradient`
(`environment/env.py`), `jax.value_and_grad` appears only in the losses of PPO,
SFL and the behaviour-cloning script (gradients with respect to *network*
parameters), and neither Jax2D's nor Kinetix's documentation mentions
differentiability. The contact geometry is branchy by construction (the `active`
flags, the SAT argmax, the reference face), so a transition gradient would be a
subgradient at best. `Params` stays a `ptree` (it costs nothing and is the Raven
idiom); the gradient work below is scope we *choose*, with its own statement of
accuracy.

**Gradients: not in scope, by decision of 2026-12-01 — since reversed.** The
operator wanted SOFO-trained RNN policies, so §M9 and `doc/differentiable.md`
now specify the differentiable path. What follows is the earlier reasoning,
kept because the prior art it cites is what a future session needs:

 The reference does not
differentiate its transition (`KinetixEnv.step` wraps the observation and the
whole `EnvState` in `jax.lax.stop_gradient`; `jax.value_and_grad` appears only
in the losses of PPO, SFL and the behaviour-cloning script), and this port is
used for policy gradients, so nothing here differentiates the step. `Params`
stays a `ptree` because a compiled program wants one, not because a gradient
does; `Solver`'s doc says the sweep is straight-line tensor arithmetic and that
its branches are frozen, which is a statement about the code and not a promise.
The differentiability work the first cut of this plan sketched — `Rune.grad`
through `Step.run` on smooth worlds, a differentiable `Level`, a block solver to
make the friction implicit — is dropped with the question. Should it come back,
the block solver's shape was `Solver.block : linear:[`Cholesky | `Batched] ->
...` over the same row data, and the corpus statement of accuracy the block
solver needed is in this plan's history.

### M9 — a differentiable rollout (M/L, not started)

**Goal.** `Rune.grad` of a policy's return through a whole episode, and a GGN
vector product on top of it, so that SOFO can train an RNN policy against a
Kinetix world. Not a differentiable *renderer* and not a differentiable level
builder: the transition and the episode loop.

**Where it stands.** Measured on 2026-12-01, at float64, on the code at
`5fd433e`:

| what was differentiated | result |
| --- | --- |
| `Step.step` without the solver | finite |
| `Solver.joints` / `contacts` / `iterate`, each alone | finite |
| `Step.step` with the solver, 1 and 10 sweeps | **NaN** |
| a 10-step `Rune.scan` rollout | ran in 0.60 s, NaN |
| a 50-step rollout | ran in 2.59 s, NaN |

So `Rune.grad` reaches through the whole scan-based step without raising —
the M8 rewrite to scans did not cost differentiability, and the gathers and
scatters it introduced are what a gradient needs — and the NaN has one cause:
`Vec2.normalize`'s derivative does not exist at zero (`[-nan; -nan]`), and a
joint at rest normalises an exactly-zero relative velocity on the first sweep.
`doc/differentiable.md` §3 has the sites and the two candidate fixes; §4 has
the risk list (contact events carry no gradient, and that matters *more* for a
curvature method than for a first-order one).

**Work.** The six stages of `doc/differentiable.md` §5, each with its gate:
regularise the norms; a `Rollout` that is one `Rune.scan` agreeing with
`Evaluate.episode`; gradients through an RNN policy against a finite-difference
corpus; `jit` and `vmap` with the parameters as arguments; SOFO to
`solve_rate = 1` on one `s` level; the same on `gfx1201`.

**Acceptance.** `d(return)/d(dense_reward_scale)` against a central difference;
`d(return)/d(gravity)` against the closed form; and the accuracy **stated on a
corpus**, with the worlds where a contact event fires named rather than averaged
into a mean. `doc/differentiable.md` §6.

**Gate.** If the regularisation of §5.1 cannot be made to agree with a central
difference to `1e-6` on a world with contacts, stop: the disagreement is a
branch decision (a contact that switches) and not a tolerance, and the honest
fallback is to state the domain — smooth stretches with a fixed active set —
rather than to widen the tolerance until it passes.

## 6. Not in scope, and where each would go

| Thing | Why not here |
| --- | --- |
| PPO, SFL, PLR, ACCEL, any optimiser | RL algorithms: a project repository's business |
| The transformer and MLP policies, the relational model | idem; `Observation.Entity` gives them their input and nothing more |
| The behaviour-cloning data loader (`data/`) | training data plumbing; `Action.valid_mask` is the one piece it needs that is an environment property |
| The editor (`editor.py`) | an application. The builders in `Level` are what an editor would call |
| The inverse renderer | a research artifact about the renderer, not an environment; `Pixel.pixel_to_world` is the camera it needs |
| `wandb`, `hydra`, `flax` | replaced by `munin`, `cmdliner` and plain records |
| A vector (SVG/PDF) backend, and GIF encoding | a figure is a PNG and a movie is a sequence of them; a vector path would be a second renderer (ADR 4), and LZW is a dependency-shaped problem for a format nobody trains on |
| MuJoCo (`mjc_*`) levels' *engines* | they are levels here; `mjc` already exists if a MuJoCo-compatible engine is wanted |

## 7. Conventions a contributor must not break

- **A step never reads a host value out of a tensor.** If it needs one, it goes
  in `Spec`, `Step.config` or `Pairing`, at construction time.
- **A stage masks, it never filters.** No dynamic shape, no `List.filter` on
  data, no `if` on a tensor.
- **Indices are int32 tensors; flags are 0/1 floats.** An int field must not be
  `Nx.cast`, and a flag must not be an int (a `cast` of a world has to work).
- **`Level_io` is the only module that knows the file format.** Nothing else
  parses JSON.
- **The training path never touches the host.** `step`, `render` and
  `Observation.get` are tensor programs; a `to_array`, a `List.map` over
  entities or a per-step allocation in that path is a regression even if the
  number looks fine on one world.
- **There is one renderer.** Anything that draws a world calls `Pixel.render`;
  a debug mark is an `Overlay`, is host data, and is drawn only by the window.
- **The reference is the specification, and the notes are where it is
  written.** A number in the code that disagrees with a note is one of the two
  being wrong; say which in the change.
- **Every public value has a doc comment**, and `litany` is the gate. Note that
  `mjc` checks this with a Python script in `doc-check`; this package must not —
  keep the gate in `litany` and `odoc`.

## 8. Decisions

The seven questions this section used to hold are answered. Each is recorded
here with what it settled, because a decision that lives only in a conversation
is one the next session reopens.

| Question | Answer | Where it stands |
| --- | --- | --- |
| Parity fixtures: a corpus recorded from JAX? | **No.** The evidence is the closed-form contact table, the physical laws, the agreement test and the golden stills. | `test/test_collision.ml`, `test/test_step.ml`, `test/test_compiled.ml`, `test/test_golden.ml` |
| The throughput target | **Met on the device, not on the host.** 10⁴ step-worlds/s with images: 1 357 on one core, 11 710 on the GPU at 256 lanes. | §3a, §M8, `bench/device.ml` |
| Gradients through the step | **Reversed on 2026-12-01: yes.** Wanted for SOFO-based training of RNN policies, so the transition is differentiated after all. Not built; §M9 and `doc/differentiable.md`. The block solver stays dropped. | §M9, `doc/differentiable.md` |
| The `(package kinetix)` stanza | **Added**, with public libraries `kinetix`, `kinetix.render` and `kinetix.eval`, the public binary `kinetix-eval`, and a `dune.lock` that now includes it. | `dune-project`, `dune.lock` |
| The block solver | **No**, with the gradients: it existed to make them differentiable. | — |
| Pixel glyphs and anti-aliasing | **Ours**: derived glyphs and a one-pixel ramp, not the reference's atlas bitmaps. A policy trained here sees a slightly different image, and that is the accepted cost of an observation that moves smoothly. | `Pixel`'s doc |
| PNG compression | **Stored deflate, for now.** Valid, dependency-free, three times the size a zlib still is, and 47 KB a still. A fixed-Huffman stage is an afternoon if the repository's figures ever want it. | `render/lib/png.ml` |

### What the device measurement says

`bench/device.ml`, `l`/`h4_cartpole`, this machine (Radeon AI PRO R9700,
gfx1201, 16 cores), per step-world, best of a few rounds, each call synced by
reading a scalar back:

| lanes | host, step | gpu, step | host, step + image | gpu, step + image |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 767 us | 11 080 us | 1 386 us | 11 600 us |
| 8 | 225 us | 1 465 us | 528 us | 1 602 us |
| 64 | 161 us | **198 us** | 468 us | **232 us** |
| 256 | 139 us | **64 us** | 737 us | **85 us** |

Three readings. **One world is not a GPU's problem**: a step is ~140 kernels of
a few hundred floats, and a launch costs more than the work, so the host wins
below ~32 lanes by up to 14×. **The renderer is the opposite**: at 500 × 500 the
GPU draws a frame in 0.86 ms against the host's 5.46 ms, because a frame is
186 000 pixels of arithmetic per shape and that is what a GPU is for. And
**the batch is where it pays**: at 256 lanes the GPU is 2.2× the host on the step
and 8.7× on step + image, which is the whole of §3a's target.

The programs are one `Rune.vmap` over `(params, state, control)` passed as
*arguments* to the compiled function. That is not a stylistic choice: a lambda
that closes over a device-typed value generalises its device before the call
site can pin it, so a `vmap` written the way `test/test_compiled.ml` writes it
(over a captured `physics`) compiles at the host and not on a device. `Step`
already has the right shape — its parameters are arguments — and a batched
environment should have it too.

The GPU and the host agree exactly: 0 difference over 192 numbers of an
8-lane batched step, and 0 over a single world's positions.

## 9. Picking the work up

1. `./dev wt new <name>`; work there, one agent per worktree.
2. Read §2 of this file, then the note of the milestone you are on. Open the
   `.mli` of the module you are implementing: the doc comment is the spec.
3. Implement, and delete the `Todo.stub` lines as you go — a milestone is not
   done while one of its values still raises.
4. Tests mirror `lib/`: `test/test_collision.ml` for `lib/collision.ml`. Assert
   with `equal ~msg` and a stated tolerance; `windtrap`'s `run` returns an int,
   so end with `ignore @@ run "name" [...]`.
5. `dune build @packages/kinetix/runtest`, then `./dev fmt`, then `./dev check`.
6. Update this file's status line, add the milestone's numbers to `doc/log.md`,
   and commit. Do not commit `dune.lock` (nothing here needs it yet).

**What is left is not a milestone, it is three decisions and one experiment.**

1. **M9, the differentiable rollout** — the current work. Read
   [`doc/differentiable.md`](doc/differentiable.md) first: it records what
   already differentiates, the one hard blocker (a NaN derivative in
   `Vec2.normalize` at zero, hit by every world at rest), the six stages with
   their gates, and the things not to do. §M9 is the milestone.
2. **Then the device, if the policy wants it.** The measurement says the GPU is
   the only way to §3a's target and that it needs ≥ 64 lanes. What is missing is
   not speed but shape: `Env.step` and `Step.step` are host-driven loops, and
   the batched path that reaches 11 710 images/s is `Rune.vmap` over
   `(params, state, control)` as arguments — which is `bench/device.ml`'s
   `make_batched_step`. Whether `Env` grows a batched form or a training loop
   calls the step directly is a design question M9 answers for the
   differentiable path and this one would answer for the plain one.
3. **Nothing else.** §8 records the operator's answers to the seven questions:
   parity fixtures are not wanted, the gradient work is not wanted, the block
   solver goes with it, the package is proper, the derived glyphs and the
   anti-aliasing stay, and the PNG encoder stays stored-deflate.

Two things a next session will otherwise rediscover: `bench/jit.ml` and
`bench/batch.ml` report *best of many rounds* with the median beside them
because this machine runs at a load average above its core count, and the
on-disk JIT cache makes a second run of the same benchmark report a compile that
never happened — set `JITCACHE=0` when a compile time is the number you want.

### Session log

- **Design pass (this one).** Interfaces for all 26 modules; `Spec`, `Params`,
  `Palette`, `Pairing`, `Suite`, `Png`, and the records and constructors of
  `Body`, `Joint`, `Thruster`, `Contact`, `State`, `Action`, `Level`, `Env`,
  `Observation.Entity`, `Overlay`, `Window`, `Metrics`. The four reference
  notes, four ADRs, this plan, the README, the level corpus and a 9-test fast
  suite. Findings worth carrying: a Kinetix world's integer fields must be
  `'d Nx.int32_t` fixed arrays rather than floats (the gathers break otherwise);
  the reference's pixel array is `[x][y][channel]`; and the renderer is on the
  training path, which is why it is a tensor program and why the package has no
  graphics dependency (ADR 4).

- **Implementation pass (this one).** M1 to M6 landed: the JSON reader/writer and
  `Level_io` (74 files, byte-identical but for `env_params`' float32 rounding),
  the manifolds, the solver and the step, the environment, the pixel path, and
  the two samplers. `Pixel.render` measures 6.5 ms against a 33.9 ms eager step
  at `l`/125 × 125, which is 0.19 of the budget §3a allows. `Step.run` built its program on
  every call, which is a mistake this pass made and then fixed (7.3 s and then
  0.4 ms a call at `m`); the numbers in `doc/log.md` are the eager program, and
  what stands between them and a batch is compile time, not correctness. Three
  interface oversights surfaced only when the code was written and are recorded
  in `doc/log.md` along with the rest of the signature changes: a centroid that
  did not fit its tuple, a `Spec` that `permute` could not see, and an
  observation type that substituted a tensor into a dtype slot.

- **Compiled-step pass (this one).** `Step.run` built its program on every call,
  so every step paid a full trace and compile (10 s at `m`, 45 s at `l`). Fixed:
  `Step.t` now holds the program, parameterised by dtype and device as ADR 3
  says. Compiled numbers at `l`: step 0.91 ms (was 42.4 ms eager), render
  1.94 ms (was 16.7 ms), compile times 45.7 s and 1.2 s. That flips the M5 ratio
  gate from 0.39 to 2.13 — the gate was passing because the eager step was slow,
  not because the renderer was cheap — and it makes the renderer, not the
  solver, the first thing M8's scans have to fix. Both numbers and the work
  order are in §M8.

- **Revised in the same pass.** `geom`, `hugin` and `mjc` were dropped after the
  first cut of this plan: `geom.viz`/`hugin` cost a host round trip and a
  painter's algorithm per frame, which is not a pixel-training budget, and
  `mjc` is a different engine whose only genuine reuse was a solver path we are
  not taking (§8). What survived from them is the architecture
  (`ptree` records, fixed buffers, compiled step, shape key) and `raylib` used
  directly.

- **Scans pass (this one).** M8's work order items 1–4 and 7 landed: the ten
  sweeps, the joint slots, the contact batches and the renderer are `Rune.scan`s,
  and the batch is measured. At `l` the compiled step compiles in 0.27 s (was
  43–46 s) at 0.74–0.91 ms a call, the compiled render in 0.02 s at 0.84–0.89 ms,
  and the ratio gate §3a states went from 2.1–2.5 to 0.93–1.20. Two interface
  values were added for it, both of them ptree descriptions of a record a scan
  now carries: `Joint.ptree` and `Contact.Manifold.ptree`; `Solver.bodies` became
  a `ptree` too and `solve_joint` takes the slot as data. Item 5 is dropped with
  the reason in §M8 (a scan's outputs cannot be unstacked without a
  shape-changing leaf map, which `Nx.Ptree` does not have) and item 6 was not
  needed at `frame_skip = 2`.

  The finding worth carrying: **the scans were not what closed the ratio.** They
  took the render from 1.94 ms to 1.4 ms and the compile from 45 s to 2.2 s;
  the remaining 40% came from making the per-pixel arithmetic separable. A
  joint's dot — six of them, at 72 µs each — was the most expensive thing in the
  frame, because `|p − c|` was computed by materialising a `[w;h;2]` offset. Both
  the half-plane and the disc are functions of a row and a column that meet in
  one pass over the grid.

  And the second finding: **§3a's throughput target is unreachable on one core.**
  296 875 shape-pixel evaluations a frame at ~2.6 ns each is 0.8 ms, and `tolk`'s
  CPU backend is a single-threaded C program. 5533 step-worlds/s without images
  and 1222 with, at 64 worlds, against the ≥ 10⁴ the section asks for. The
  renderer is at its memory floor; the number or the parallelism has to move, and
  that is §8's decision, and the GPU meets it.

- **Differentiability pass (this one).** The operator wants SOFO-trained RNN
  policies, which reverses §8's answer on gradients. No code was written for it:
  the pass was a probe, and it is written up in
  [`doc/differentiable.md`](doc/differentiable.md) with §M9 as the milestone.

  What the probe says. `Rune.grad` against `Step.step` **works** — through
  `Collision`'s `argmax`/`argsort`/`take`, through the scan-based
  `Solver.iterate`'s gathers and scatters, in float64 — and a 50-step rollout
  differentiates eagerly in 2.6 s. So the M8 rewrite to scans did not cost
  differentiability; it is what makes a gradient through a rollout thinkable.

  What it also says: the gradient of a world **at rest** is NaN, and there is
  one cause. `Vec2.normalize`'s derivative does not exist at zero
  (`[-nan; -nan]`, against `[0; 1e8]` at `|v| = 1e-8`), and a joint whose
  attachment points move together normalises an exactly-zero relative velocity
  on the first sweep of every episode. The forward pass is fine because
  `zero_to_one` guards the length; the derivative is not. That is presumably
  why the reference wraps its whole transition in `jax.lax.stop_gradient`, and
  it is the first thing M9's work order fixes — with an epsilon in `Vec2`'s doc
  comment and a finite-difference gate, not with a mask (`0 × NaN` is still
  NaN).

  The note also carries the risk that matters more for a curvature method than
  for a first-order one: contact events — a flag flipping, the SAT axis, the
  reference face — carry no gradient, so a GGN built across a step where the
  active set changes is wrong rather than noisy. M9's gate says to state the
  domain rather than to widen the tolerance.

  **Housekeeping, and a warning for the next session.** This branch was merged
  into `main` and a concurrent session in the same checkout reset `main` past
  it; the work survives on branch `kinetix` (`5fd433e`) but `main` does not
  contain it. `doc/differentiable.md` §0 says so at the top, because a cold
  session that finds `packages/kinetix/` untracked in `main` will otherwise
  rebuild what is already here.
