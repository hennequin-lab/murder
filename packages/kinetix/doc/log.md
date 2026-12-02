# kinetix — log

Numbers from the milestones of [`plan.md`](plan.md), in the order they landed.
Every entry states what was measured, on what, and what it was measured with, so
a later change can be compared against it. The tests below are the package's own
(`dune build @packages/kinetix/runtest`).

## M1 — the level file

- **74 of 74** level files read: 10 at `s`, 24 at `m`, 40 at `l`, each read at
  the capacity its `static_env_params` names and each accepted by
  `Level.validate`.
- **Round trip**: `write_string ∘ read` reproduces `env_state` and
  `static_env_params` byte for byte on all 74 files, and `env_params` up to
  float32 rounding. The file records `env_params` as float64 (the reference's
  dataclass holds Python floats) while a level's parameters are float32, so 666
  of the 1554 literals of `env_params` come back rounded — the one named
  difference, and the only one: the state's literals are float32 already.
- **Collision matrices**: the recomputed matrix agrees with the stored one on
  all 74 files, which is the reference's scan reproduced exactly (the same joint
  visited `J` times, four writes per pass, later write wins).
- `expand` grows a level to `l`'s capacity, renumbers circle-pointing indices
  and revalidates.
- 5 tests (`test/test_level_io.ml`) and 4 (`test/test_json.ml`); the JSON writer
  reproduces CPython's `repr` for floats, which is what makes the format a
  format.

## M2 — manifolds

The three generators are the reference's: circle-circle by centre distance,
circle-polygon by the clamped closest point on four masked edges, polygon-polygon
by SAT, reference/incident faces, reference space and clipping, with the
`-99999` separator, the `0.01` face-flip epsilon and the second manifold gated on
both incident vertices being strictly inside. A slot is active when the shapes
are, the modes allow it, the collision matrix allows it and the geometry
overlaps. Exercised by the four step tests below, which are closed-form worlds.

## M3 — the solver and the step

Four tests (`test/test_step.ml`), each with its tolerance:

| Law | Tolerance | |
| --- | --- | --- |
| A free body falls by `g dt² n(n+1)/2` over 10 steps | 1e-4 | passes |
| A ball dropped on the floor rests inside `slop + dt·v` | 1e-6 | passes |
| Two equal balls exchange momentum through an elastic contact | 1e-3 | passes |
| A thruster lifts by `power·base_thruster_power·dt/m` | 1e-3 | passes |

(The tolerances are the plan's; the assertions are `≤` and each failure prints
the residual, so a regression shows the number.)

Eager cost at `l` and the `h4_cartpole` level: **33–39 ms per step** (10
sweeps, 6 sequential joints, 4 + 10 + 1 pair lanes), measured warm with
`bench/pixel.ml`.

## M4 — the environment

Six tests (`test/test_env.ml`): one environment step is `frame_skip` physics
steps; the budget ends the episode; auto-reset returns the next episode's state
and observation while the reward and flag describe the one that ended; without
auto-reset the terminal state is returned; a NaN ends the episode; the dense term
is zero on the first step. Reward semantics are the reference's: the first
terminating substep's reward, the hazard winning, the dense term once per
environment step.

## M5 — the pixel path

- `Pixel.render` is one tensor program: a `[w;h]` convex coverage per shape
  (half-plane minimum for polygons and the floor, distance for circles, a disc
  and a triangle for the joint and thruster glyphs), composited in the
  reference's painter order with `lerp` over one-pixel anti-aliased coverage.
- **Cost**: 125 × 125 at `l`, 296 875 shape-pixel evaluations per frame.
  Measured at `l`/`h4_cartpole`, warm, 50 iterations, wall clock (`Sys.time`
  would sum the threads the kernels run on): **render 6.2–6.5 ms, step 35–39 ms,
  ratio 0.17–0.19** against the plan's gate of 1.5. The renderer is under a
  fifth of the physics it illustrates, which is the number M5 exists to
  produce.
- Seven tests (`test/test_render.ml`): the camera (`world_to_pixel` and
  `pixel_to_world` are exact inverses), the `[x][y][c]` axis order, one world
  unit being exactly `pixels_per_unit` pixels, the floor drawn from slot 0 with
  its rotation ignored, the walls and ceiling absent, and anti-aliasing making a
  billiard's boundary move smoothly.
- The joint and thruster glyphs are a **fixed pixel size** (a 3 px radius and
  an 8 px triangle) rather than a size in world units, as the reference's atlas
  is: a glyph that scaled with `pixels_per_unit` turns a still at
  `downscale = 1` into a picture of three dots.
- Stills go through `kinetix_render.Png` (stored-deflate, 4 tests) and the
  window blits the same raster, so a figure and a training observation cannot
  disagree.

## M6 — the distributions

Three tests (`test/test_sample.ml`), over five draws per capacity:
determinism (the same key draws the same level), the fixture's four fixated
slots, at most one agent and one generated goal, a goal present (a blue floor
counts — the reference paints it one time in four), at least one valid action
channel, and `Level.validate` — the mass consistency and index checks — on every
draw.

The sampler is **host code**: it draws with host keys and builds with `Level`'s
builders. It runs once per episode reset, not once per step, so it is outside the
pixel budget; the tensor-program version (gathers and scatters over the fixed
arrays, so that `Rune.vmap` draws a batch) is the deferred half of M6 and of
M8's batch path. `State.permute` — the last step of every draw — is a tensor
program.

## M7 — evaluation

`Metrics`, `Evaluate`'s loop and the `eval/bin` command line are in place, and
the command line has the munin entry point: `--munin` starts a session of
experiment `kinetix-eval`, logs the four `eval/*` keys `Metrics.to_assoc` owns
at step 0, and finishes it, so `dune exec -- munin runs` lists the evaluation
with its suite, attempts and policy as params. A run of `s` × 2 attempts
writes exactly:

```
eval/return, eval/length, eval/solve_rate, eval/solve_rate_best_of_k
```

**What is not written is the acceptance test.** The four claims of §M7 — a
scripted controller solves a known level, a fixed seed reproduces a random
policy's numbers exactly, the means are over levels and not attempts, and
`best_of_k` recovers `solve_rate` at `k = 1` — are checkable and none of them is
checked yet: there is no `test_metrics.ml`. The command line is also only
reachable by path (`kinetix_eval.exe`), because a hyphenated `public_name`
needs the package stanza that §8, question 4 defers.

## M8 — the compiled step, and the scan that is left

`Step.run` used to call `Rune.jit` on **every** call. `Rune.jit` caches its
programs inside the value it returns, so each call built a fresh, empty cache and
paid a full trace and compile — 10 s a call at `m`, 45 s at `l`. That was a bug
in this package, not a property of Raven, and it is fixed: `Step.t` now *is* the
program, compiled once per (dtype, device), and `Step.run` applies it.

Measured at `l`/`h4_cartpole`, warm, this machine, `bench/jit.ml`:

| | eager | compiled, per call | compile |
| --- | --- | --- | --- |
| `Step.run` | 36–42 ms | **0.8–0.9 ms** | 43–46 s |
| `Pixel.render` | 16 ms | **2.0 ms** | 0.07–1.2 s |
| render / step | 0.4 | **2.1–2.5** | |

The eager and compiled paths agree to `1e-5` relative over 50 steps of a world
with contacts (`test/test_compiled.ml`), so the compiled program is the same
physics and not an approximation of it.

The two compile times differ by a factor of twenty between runs of the same
`bench/jit.ml`, which is worth a note for whoever reads the next table: the
renderer's 0.07 s is a warm kernel cache, the step never gets one at 296 875
coverage tests a frame. Quote ranges, not digits.

Three readings. The compiled step is 45x the eager one, which is the speed-up the
design promised. Compiling is the remaining cost, and it is the product of the
loops unrolled inside the program (`solver_iterations` x joints and contact
batches, plus the renderer's shapes). And the **M5 ratio gate fails on the
compiled path** (2.13 against 1.5): it passed before only because the eager step
was slow, so the renderer — not the solver — is the stage the scans have to fix
first. Plan §M8 is the work order: `Solver.iterate`, `Solver.joints`,
`Solver.sweep_pair`, then `Pixel.render`'s three scans, then the batch.

`lib/todo.ml`, the placeholder helper the skeleton raised from, is gone: nothing
calls it.

The pass that answered those items is the next section.

## M8 — the scans

Four loops came out of the graph and became `Rune.scan`s, in the order plan §M8
puts them: `Solver.iterate` (the ten sweeps), `Solver.joints` (the joint slots),
`Solver.sweep_pair` (the contact batches) and `Pixel.render` (one scan per kind
of thing drawn). A scan compiles its body once and iterates it, so the
iteration count multiplies the program's *trip count* rather than its node
count — which is the whole of M8's first five items. The physics did not move:
`test/test_compiled.ml` holds 50 steps of the compiled step to 50 of the eager
one, and it passed after every one of the four, unrerun.

At `l`/`h4_cartpole`, warm, `bench/jit.ml`, best of 50 short rounds:

| | before | after |
| --- | --- | --- |
| `Step.run`, trace + compile | 43–46 s | **0.27 s** |
| `Step.run`, per call | 0.91 ms | **0.74–0.91 ms** |
| `Pixel.render`, trace + compile | 0.07–1.2 s | **0.02 s** |
| `Pixel.render`, per call | 1.94 ms | **0.84–0.89 ms** |
| render / step | 2.1–2.5 | **0.93–1.20** |

At `m`/`arm_hard`: compile 0.25–0.33 s, step 0.40 ms, render 0.46 ms, ratio
1.14. Both compile gates (5 s at `m`, 20 s at `l`) are met by an order of
magnitude and the ratio gate (1.5) is met.

**The measurement is harder than the change, and the reason is written down
here because it will bite again.** This machine runs at a load average of
15–20 on 16 cores — another checkout's benchmark sweep — and one batch of 20
calls of the same binary varies by 50% between runs. Every number above is
therefore the *best* of 50 rounds of 4 calls, with the median printed beside it
by `bench/jit.ml`; the medians are 30–60% above the bests, which is contention
and not the program. Quote the best, quote the load, and do not compare two
digits from two runs.

### What the renderer needed beyond the scans

The scans made the renderer compile in 20 ms but left it at 1.4 ms — the ratio
gate was still failing at 1.6 — so the work was not the graph but the per-pixel
arithmetic. Four changes, in the order they paid:

- **The half-plane is separable.** `a·py` is a function of the row and
  `c − b·px` of the column, so the two meet in one subtraction over the grid and
  the ramp `0.5 − d` is that subtraction, not a second pass. The literal
  transcription of the cross product wrote the grid six times; this writes it
  once.
- **The disc is separable too, before the square root.** `(x − cx)²` is `[w;1]`
  and `(y − cy)²` is `[1;h]`. Materialising the `[w;h;2]` offset — which is what
  the obvious transcription does, and what this did — made **a joint's dot the
  most expensive thing in the picture**: 6 joints and 2 thrusters cost 0.6 ms of
  a 1.3 ms frame, more than the 12 polygons. Measured by disabling each stage in
  turn, which is how it was found.
- **The edge axis is last**, `[w;h;k]`, so the minimum that turns a polygon's
  half-planes into one coverage reads along a contiguous axis. Over a leading
  edge axis it walks the grid `k` times with a stride of a whole image.
- **The edge mask is an offset, not a multiply.** An unused vertex slot, a
  degenerate shape and a zero-length edge all get their `c` pushed to `1e6`
  pixels, which is outside any picture; the mask then costs one operation per
  edge instead of one per pixel, and the clamp `cover` already applies is the
  only clamp.

The picture did not change: `test/test_render.ml` (7 tests, including the
anti-aliasing ramp and the golden PNGs) and `test/test_pixel.ml` passed after
each step.

### The batch

`Rune.vmap` maps over axis 0 and hides the lane axis from `Nx.shape`, so
`Step.step` and `Pixel.render` batch unchanged — including the concatenate-and-
slice that splits polygons from circles, which is where a visible lane axis
would have made a batch of worlds a batch of *slots*. That is now a test
(`test/test_compiled.ml`: eight lanes of the step and of the render agree with
eight separate runs).

`bench/batch.ml`, at `l`, one belted program per row, per step-world, best of 30
rounds:

| lanes | step | step + image | step / one world | image / one world |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1046 us | 1685 us | 1.44 | 0.81 |
| 8 | 225 us | 730 us | 0.31 | 0.35 |
| 64 | **177 us** | **774 us** | **0.24** | **0.37** |
| 512 | 132 us | 930 us | 0.18 | 0.45 |

One world, one call, both compiled: step 0.73 ms, step + render 2.09 ms. So the
step amortises 5.9x by 64 lanes and the image 2.7x, and the image's per-world
cost turns back up past 128 lanes (930 us at 512) — the renderer is bandwidth
bound and a lane past the last cache level buys nothing.

A 256-step rollout, one compile: at 64 worlds, **180.7 us a step-world and 818.4
us a step-world with an image — 5533 step-worlds/s and 1222 images/s**;
compiling the rollout costs 3.6 s without images and 13.9 s with, which is the
one number in this table that a training loop pays only once.

**§3a's throughput target is not met and the target is the thing to look at.**
It asks for ≥ 10⁴ step-worlds/s with images; this is 1.2 × 10³, eight times
short. The reason is structural, not tuning: 296 875 shape-pixel evaluations a
frame at ~2.6 ns each is one core's worth of work, and `tolk`'s CPU backend
compiles a single-threaded C program — it does not use the other fifteen cores.
10⁴ step-worlds/s with images at this picture is ~1 ns a shape-pixel, which
needs those cores (16 lanes of process, `Rune.pmap`, or a GPU). The measurement
to have before changing the target is the training run's own batch size and
steps per second, which is §8's question 2 and still the operator's.

### Two items of the work order not done, and why

- **`Step.replay` as a scan** (§M8 item 5). The scan itself is easy; returning
  `State.s array` is not. A scan's outputs are stacked along a new leading axis
  and `Nx.Ptree`'s leaf map is *shape-preserving* — `walk_fixed` cannot express
  "index this leaf at `i`", because the result's shape depends on the input's.
  Unstacking a batched state therefore wants a hand-written slice of every leaf
  the state has, ~70 of them, which would rot with every field. `replay` stays a
  host loop over the one compiled program (so the trace and compile are still
  paid once) and its doc comment now says so and says what to write instead for
  a rollout inside a program: `Rune.scan` over `Step.run`, which `bench/batch.ml`
  does.
- **`Env.window` as a scan** (§M8 item 6). Not needed: `frame_skip` is 2 at every
  capacity, so the unrolled cost is one extra copy of a step whose graph is now
  one sweep. The profile never showed it.

## What the interfaces gained, as they were implemented

The design skeleton could not express five things it asked for, and each was a
signature change rather than a hidden cast:

- `Body.mass_properties` returns `(area, cx, cy, inertia)`: a centroid is two
  numbers.
- `State.select_position`/`select_pose` take an **int32** index tensor, as their
  own doc says, not a float one.
- `State.permute` and `Sample.permute` take a `Spec.t`: the fixture prefix is a
  capacity, and it is not recoverable from a state.
- `Solver.warm_start`/`contacts`/`iterate`/`apply_impulses` take `~pairing`
  (and `~batch`): the pair table and the sweep width are structural, and a state
  does not carry them.
- `Action.noop`/`sample` take a dtype; `Level_io.read` takes a dtype;
  `Sample.sample` returns a float32 world (a level file is float32) and a caller
  casts.
- `Observation.v` is `('s,'d) value` (the old spelling substituted a tensor type
  into the dtype slot); `Entity`'s two index tables are `int32`; the entity
  encoding has eleven fields, and no per-node gravity column (stated in the
  `.mli`: gravity is global and the other two encodings carry it once).
- `Evaluate`'s policy is a function from an observation and a key to an action,
  as its own prose says, not an observation value.

## The gaps after M8

Three things the milestones asked for were not there when M8 finished: M2's
acceptance table, M5's stills, and an entry point for either the viewer or the
tracked run. All three are tests or `main`s now, and each one was checked by
breaking the code it covers and watching it fail.

**The contact table** (`test/test_collision.ml`, 9 tests) is the closed form M2
asks for: a circle on a circle, the same contact with the slots reversed, a
circle in a corner, two rectangles overlapping by `d`, a rotated rectangle on an
axis-aligned one, and a triangle on a rectangle, each with normal, penetration
and point to `1e-6`; then the invariants over arbitrary poses (unit normals,
zeros in an inactive slot, the circle's point on its rim, the reference's
sign rule for a circle-polygon normal), the collision matrix's mask, and
`should_collide`'s mode table.

Writing it found two conventions that the obvious guess gets wrong, and both are
the reference's rather than the port's:

- **A polygon pair's contact point is on the *incident* face, not the reference
  face.** Reference space clips the along-face coordinate and leaves the depth
  coordinate alone, so the point sits inside the other shape by the penetration.
  The test failed on the reference-plane expectation, the note's §3.3.3 was read
  again, and the test now says which it is.
- **A circle-polygon normal flips when the circle is wholly inside the
  polygon.** It runs from the circle into the polygon when the circle is
  outside and from the boundary toward the centre when it is inside, which the
  invariant now states with the inside case detected the way the reference
  defines it (`penetration` is the radius).

**The stills** (`test/test_golden.ml`, one table over three rows) are one shipped
level per set — `s/h0_weak_thrust`, `m/h0_unicycle`, `l/h4_cartpole` — rendered
and encoded to PNG, compared byte for byte with a committed fixture under
`test/fixtures/golden/`. They are made by `kinetix_level --still PATH`, a new
flag that is the same `Pixel.render` then `Png` path a figure takes, so
regenerating one is one command and the failure message names it. A PNG here is
a fixed 47 068 bytes (stored deflate), so a mismatch is a pixel and the failure
says which byte.

**The entry points.** `tools/kinetix_view` opens a `Window` on a level and runs
it — the raylib path had no `main`, so nothing had ever called it; on a machine
with no display it fails with the message the interface promises. `kinetix_eval
--munin` starts a munin session of experiment `kinetix-eval`, logs the four
`eval/*` keys at step 0 and finishes it, and the run's params record the suite,
the attempts and the policy; `dune exec -- munin runs` lists it.

One interface grew because the viewer needed it: `Window.open_` takes `?params`,
because a level records its own and a viewer that stepped with
`Params.default` would show a different world from the one the file describes.
The documented `with_motor ~key ~channel` never had labels; its doc now matches
its signature.

**The metrics table** (`eval/test/test_metrics.ml`, 5 tests) is §M7's
acceptance. The reduction is tested on made-up episodes rather than on a level,
because the arithmetic is what is being checked and a level's return is the
physics' business: a hand-built table with two levels of unequal attempt counts
pins the mean over *levels* as against the attempt-weighted mean a reader
assumes, `best_of_k`'s plug-in estimate, and that the four keys a tracked run
logs are `eval/`'s and no others. Then the loop: `s/h2_one_wheel_car` driven by
a constant `[1;0;0;0;0;0]` (motor channel 0 forward) reaches its goal in a few
dozen steps, so `Evaluate.run` reports `solve_rate = 1`, and its return and
length are the episode's; and a random policy on two levels of `l` under a fixed
key is the same four numbers to the last bit, twice. Both reduction tests were
checked by making the reduction wrong — a mean over attempts fails the first, a
`best_of_k` that ignores `k` fails the second.

The command line is still reachable only by path until §8's question 4 adds the
package stanza and a `public_name`.

## The device, and the seven decisions

The plan's §8 asked seven questions; the operator answered them, and the
answers are recorded there rather than here. What needed measuring was the
second one — the throughput target was a guess calibrated on the reference's
claims — and the machine it was measured on has an AMD Radeon AI PRO R9700
(Navi 48, `gfx1201`), which is the processor `rig`'s AMD driver and `nx.amd`'s
kernels target: RDNA4, and the one GPU the driver has run on alone.

**It works, and it is exact.** `Rig_gpus.open_ "amd:0"` opens the card through
Linux's `amdgpu` with no ROCm runtime — only `comgr`, from `/opt/rocm`, to
compile the programs `Rune.jit` makes. A compiled step, a frame and a batched
rollout run on it, and they agree with the host to the last bit: 0 difference
over 192 numbers of an 8-lane batched step and 0 over a single world's
positions.

`bench/device.ml`, `l`/`h4_cartpole`, per step-world, best of a few rounds, each
call synced by reading a scalar back:

| lanes | host step | gpu step | host step + image | gpu step + image |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 767 us | 11 080 us | 1 386 us | 11 600 us |
| 8 | 225 us | 1 465 us | 528 us | 1 602 us |
| 64 | 161 us | 198 us | 468 us | 232 us |
| 256 | 139 us | **64 us** | 737 us | **85 us** |

**One world is not a GPU's problem.** A step at `l` is about 140 kernels over a
few hundred floats, and a GPU launch costs more than one of them computes: the
host wins below ~32 lanes, by 14x at one. The single-world table says the same
from the other side — a step is 7.1 ms on the card against 0.70 ms on a core,
while a *frame* at 500 × 500 is 0.86 ms against 5.46 ms, because a frame is
186 000 pixels of arithmetic per shape and the card is idle waiting for no one.

**The batch is where it pays, and it clears §3a.** At 256 lanes the card costs
64 us a step-world and 85 us with an image: **15 500 step-worlds/s and 11 700
images/s** against the host's 1 357, and the 10⁴ the plan guessed at is met —
on the device, at ≥ 64 lanes, and nowhere on the host. §3a's number turned out to
be a good guess about the *device* and a wrong one about the CPU.

**The shape that reaches it is the one thing worth carrying forward.** The
programs are one `Rune.vmap` over `(params, state, control)` passed as
*arguments*; a lambda that closes over a device-typed value generalises its
device before the call site can pin it, so the `vmap` that `test/test_compiled.ml`
writes — over a captured `physics` — compiles at the host and not on a device.
`Step` already has the right shape, because its parameters are arguments. A
batched environment should too, and that is the one piece of work left between
this package and a policy: not speed, shape.

**The package is a package.** `dune-project` grew the `(package kinetix)` stanza,
the three libraries are public as `kinetix`, `kinetix.render` and `kinetix.eval`,
`kinetix-eval` is a public binary (so the plan's demo command works), and
`dune.lock` was relocked — it is committed now, which the plan deferred until
the package needed it. Relocking also moved the pinned opam-repository snapshot,
which is the lock's business and not this package's.

## M9 — the differentiable rollout

`Vec2.normalize` (`v / max (norm v, 1e-6)`), `Vec2.norm` and `Vec2.hypot`
(double-`where` around `sqrt`), `Collision.polygon_polygon`'s `atan2` on
zero-length inactive faces, and zero-slot denominators in `Body.recompute_mass`
and `Step.motors` were regularised or guarded so both forward mode (`Rune.jvp`,
`Sofo.sketch`) and reverse mode (`Rune.value_and_grad`) are finite everywhere,
including worlds at rest and inactive slots. The existing 78 tests — byte-exact
golden stills, closed-form contact geometry and seeded random evaluations
included — did not move.

Writing `test_rollout.ml` caught a pre-existing bug in `Reward.counts` and
`Observation.attention`: `Contact.Manifold.m` has shape `[num_pairs; slots]` for
all three pair kinds (`slots = 1` on circle pairs), and only `Polygon_polygon`
reduced axis `1`. On `Circle_polygon`, `[ncr] * [ncr; 1]` broadcast to
`[ncr; ncr]`, so a circle touching the floor falsely triggered distant polygon
goals and hazards, and `Observation.attention` raised in `Nx.scatter` under
Raven `4b243d3`. Both now reduce axis `1` with `Nx.max ~axes:[ 1 ]` across all
three pair kinds.

`Kinetix.Rollout` adds the pure tensor-program episode step (`step`,
`step_control`), open-loop sequence scan (`actions`) and closed-loop joint
policy-environment scan (`scan`), with `window` scanned over `frame_skip`
(cutting cold compile time from 12.2–17.8 s to 7.4–9.6 s on `s` at `T = 50`) and
optional `~remat:true` and `~reset`. `Reward.goal_offset` (`[2]`) and
`Action.channels` / `Action.effort` expose smooth per-step vectors for
`Sofo.mse`.

11 new tests (`test/test_vec2.ml`: 4, `test/test_rollout.ml`: 7; total 89 tests
across 18 suites):

- `Step.step` at rest on `s/h2_one_wheel_car` matches central finite differences
  to `1e-6` across `dt`, `joint_stiffness`, `base_friction` and motor drive;
- `Rollout.actions` and `Rollout.scan` match `Evaluate.episode` across all 10
  levels of `s` at `float64` (`returns`, `length`, `solved`, `goal_distance`) to
  `1e-6` (observed `<= 1.1e-15`);
- `d(goal_distance)/d(gravity_y)`, `d(returns)/d(gravity_y)` and
  `d(returns)/d(dense_reward_scale)` match their algebraic closed forms to
  `1e-11`;
- across all 10 levels of `s` (`bench/grad.exe -- --corpus`, `T = 20`, 10
  sweeps), `|jvp - grad · u| <= 5.6e-17` and absolute central-difference error
  is below `1e-8` on every level.

Compiled `float32` throughput (`bench/grad.ml`, 16-unit RNN, `k = 16` SOFO
tangents):

- `s` (`T = 50`, 64 lanes): `grad` 998 ms (312 µs/step-world) on `gfx1201` vs
  1 240 ms on host; `sofo` 398 ms (**124 µs/step-world**) on `gfx1201` vs
  2 294 ms on host, agreeing to `1.10e-6` relative on `grad`, `4.90e-7` on `c`
  and `6.13e-7` on `ggn`.
- `l` (`T = 20`, 64 lanes): `grad` 1 559 ms (1 218 µs/step-world) on `gfx1201`
  vs 1 910 ms on host; `sofo` 676 ms (**528 µs/step-world**) on `gfx1201` vs
  4 060 ms on host.
