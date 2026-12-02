# The differentiable path

**Status: wanted, not built.** This is the hand-off for making a Kinetix
rollout differentiable so that SOFO can train RNN policies against it. It
records what was measured on 2026-12-01 — which parts of the step already
differentiate, where the first wall is and what causes it, and the work order
that follows — so that the next session starts from evidence instead of
re-deriving it.

Read this with [`plan.md`](plan.md) §M9, which is the milestone this note
specifies, and §M8, which is why the step is a `Rune.scan` and not a graph of
tens of thousands of nodes. That rewrite is what makes a gradient through a
rollout thinkable at all.

## 0. Before anything: where the code is

As of 2026-12-01 the Kinetix work is **on branch `kinetix` (`5fd433e`), not on
`main`**: it was merged into `main`, and a concurrent session in the same
checkout reset `main` past it. `packages/kinetix/` therefore shows as untracked
in `/home/hennequi/code/modern/murder`. Merge or rebase the branch first — do
not work on `main` until it holds the package, and check `git log main --
packages/kinetix` before believing anything else in this note.

The rest of this note describes the tree at `5fd433e`, where `./dev check` is
green and `@packages/kinetix/runtest` is 78 tests.

## 1. What is wanted

SOFO (this repository's `packages/sofo`) estimates curvature from a loss, its
gradient, and Gauss-Newton-vector products along random directions. Training an
RNN policy against Kinetix therefore needs, per episode:

1. a **loss** that is a function of the rollout — the return the policy earned;
2. `Rune.grad` of that loss with respect to the **policy's** parameters, and
   through them with respect to the environment's transition, because the
   policy's action at step `t` changes the state at step `t + 1`;
3. a **GGN-vector product**, which is a `jvp` of the gradient
   (`Rune.jvp' (Rune.grad' g)`) — the same shape `doc/02-derivatives.md` of the
   Rune manual demonstrates.

So the environment's *transition* has to be differentiable, and that is a change
of scope: [`plan.md`](plan.md) §8 recorded "no gradients" on 2026-12-01 and this
note reverses it. The reference does not do this — `KinetixEnv.step` wraps the
observation and the whole `EnvState` in `jax.lax.stop_gradient`, and
`jax.value_and_grad` appears only in PPO/SFL/BC losses — so there is no prior
art to port, only prior art to *read*.

## 2. What already works, measured

The probe: an `s` level read at float64, `Step.step` differentiated with
`Rune.grad (Params.ptree ())`. Everything below ran **without raising**, on the
current code, with no changes:

| what was differentiated | result |
| --- | --- |
| `Step.step` with `~iterations:0 ~warm_start:false` (gravity, manifolds, motors, thrusters, advance) | finite |
| `Solver.joints`, `Solver.contacts`, `Solver.iterate` each on their own | finite |
| `Step.step` with the solver at 1 and at 10 sweeps | **NaN** (see §3) |
| a 10-step `Rune.scan` rollout, gradient w.r.t. `Params` | ran, 0.60 s, NaN |
| a 50-step rollout, same | ran, 2.59 s, NaN |

Three findings worth keeping:

- **The scan rewrite of M8 did not cost differentiability.** `Rune` has
  forward-mode rules for the indexed primitives the solver and the collision
  module lean on — `take` (`Gather`), `scatter` (`Scatter`), `where`, the
  extremum reduction — and reverse mode follows from them. The M8 work replaced
  every static `Nx.get [I j]` with a data-indexed gather; that is *better* for
  this purpose, not worse, because a gather differentiates where an index does
  not.
- **The dtype matters and is already available.** `Level_io.read Nx.float64`,
  `State.cast`, `Params.cast` and `Action.cast` mean the whole world can be
  differentiated in float64 while the training path stays float32.
- **Eager reverse mode is affordable for a first prototype.** 50 steps of the
  full step plus collision in 2.6 s, unoptimised, on a host. Getting that under
  jit (see §4.6) is a separate question.

`Step.t`'s `program` is a `Rune.jit`, so **`Step.run` is not differentiable and
must not be used on this path**. `Step.step` is the differentiable one; the two
agree to `1e-5` (`test/test_compiled.ml`), which is what lets a prototype be
developed eagerly and then moved under a jit.

## 3. The one hard blocker, and its cause

`Vec2.normalize` has a **NaN derivative at exactly zero**, and a world at rest
is full of exact zeros:

```
d(normalize)/dv at v = 0       : [-nan; -nan]
d(normalize)/dv at |v| = 1e-8  : [0; +1e+08]
d(normalize)/dv at |v| = 1     : [0; +1]
```

The forward pass is fine — `zero_to_one` maps a zero length to one, so a
zero-length vector normalises to zero — but the *derivative* of that quotient
does not exist and `Rune` returns NaN rather than a subgradient. A joint whose
attachment points move together has exactly-zero relative velocity, so
`solve_joint`'s `direction` is a normalise-at-zero on the first sweep of every
episode: the NaN enters there and then poisons every parameter's gradient,
because a masked branch's cotangent is `0 × NaN = NaN`.

The sites: `lib/solver.ml`, `solve_joint`'s `let direction = Vec2.normalize
relative`; `lib/collision.ml`, `circle_circle`'s `Vec2.normalize offset` and
`circle_polygon`'s `Vec2.normalize (...)`. Note that the *first* two are
harmless in the common case (two distinct centres) and the joint one is the one
that fires, but a probe that only fixes the joint is not a fix.

The cure is a regularisation with a **stated epsilon**, not a mask: a mask
(`where (n = 0) 0 (v / n)`) still multiplies an infinite derivative by zero.
The two candidates are `v / sqrt (|v|² + ε²)` and `v / max (|v|, ε)`, and both
change the forward numbers in the third decimal of `ε` — so the choice is a
stated accuracy, and it belongs in `Vec2`'s doc comment next to the function,
not in a call site. **Do not** try the fix and stop when the NaN disappears:
check the finite difference in §5.1, because a regularised normalise that is
still too sharp (ε = 1e-18 gives a derivative of 1e9) turns NaN into a
plausible-looking wrong number, which is worse.

## 4. The rest of the risk list, in the order it will bite

1. **Contact events have no gradient.** The `active` flag, the SAT axis choice
   (`argmax`/`max` over separations), the reference-face and incident-face
   choice (`argsort`), the polygon pair's second manifold, and the friction
   clamp are all piecewise constant. Their gradients are zero or frozen, which
   is the usual subgradient of a projection and is exactly what the reference's
   `stop_gradient` buys it. **This matters more for SOFO than for a first-order
   method**: the GGN is a curvature estimate, and a step in which the active set
   changes makes it wrong rather than merely noisy. State the domain (smooth
   stretches within a fixed contact set), or smooth the contacts, or accept a
   bias — but decide, and write the decision down.
2. **`sqrt` at zero elsewhere.** `Vec2.norm` is `sqrt` of a sum of squares: a
   dead circle's `radius` is zero, a polygon's unused vertex slots give
   zero-length edges, and `Collision` norms both. Forward is fine (masked);
   the derivative is `1/(2·0)`. Audit every `Nx.sqrt` and `Vec2.norm` for a
   possibly-zero argument before chasing individual NaN reports.
3. **`Nx.abs` and `Nx.sign`** in the joint-limit row (`Vec2.sign_of`,
   `Vec2.indicator`) — zero derivative, fine, but it means a joint sitting
   exactly on its limit has a dead gradient. Same class as §4.1.
4. **`Nx.cast` of a comparison** (the `indicator` idiom, used everywhere as the
   0/1 flag mask) — differentiating a boolean gives zero. That is the masking
   *working*: the impulse flows, the mask does not. Expect it; do not "fix" it.
5. **Memory and compile.** Reverse mode over `T` steps keeps the forward values
   live unless checkpointed. `Rune.remat` exists and `mjc`'s `horizon_remat` is
   the precedent in this repository; `Rune.scan`'s backward pass is a loop (its
   cotangents are stacked per row), which is what keeps the graph a loop.
   Measure before optimising, but plan for `remat` at T in the hundreds.
6. **`Rune.jit` around `Rune.grad`, and around `vmap`.** The composition that
   must work is `Rune.jit (Rune.grad (fun params -> loss (vmap rollout)))` — and
   it is exactly where `bench/device.ml` records a typing trap: a jitted lambda
   that *closes over* a device-typed value generalises its device before the
   call site can pin it, so the parameters must be **arguments** of the jitted
   function, not captures. `Step.t` already has that shape; a `Rollout` should
   too. For SOFO, per-example gradients are usually what the sketch wants, i.e.
   `vmap (grad f)` rather than `grad (vmap f)`; both should be measured.
7. **The episode loop is host code.** `Env.window` steps `frame_skip` substeps,
   takes the reward of the *first terminating substep* and not the sum, and
   auto-resets. A differentiable rollout cannot be that loop: it must be one
   `Rune.scan` with the done/auto-reset logic as 0/1 masks (`Reward.solved`,
   `Reward.founded` and `Result.done_` are already floats, which is what makes
   this expressible). Reproducing the reference's episode semantics inside a
   scan is a design task, not a transcription — and it is the piece most likely
   to quietly disagree with `Evaluate.episode`.
8. **The pixel path is not in the first cut.** `Pixel.render` is differentiable
   in principle (`lerp`, `clamp`, `sqrt`, `min`, gathers through the colour
   tables), and `d(image)/d(gravity)` was the acceptance M8 once asked for. But
   an RNN policy on 125 × 125 pixels with SOFO is three hard things at once.
   Start on the symbolic observations (`Observation`'s entity/vector encodings),
   keep the renderer out of the graph, and revisit only once the vector path
   trains.

## 5. Work order, each stage with a gate

1. **Regularise the norms** (`Vec2.normalize`, and audit the `sqrt`s of §4.2)
   with a stated epsilon in the doc comment. *Gate*: the 78 existing tests
   unchanged (the regularisation must be smaller than their tolerances), a new
   unit test that `Rune.jvp` of `normalize` is finite at zero, and — the one
   that matters — `Step.step`'s gradient finite on `s/h2_one_wheel_car` at rest
   and agreeing with a central difference to a stated tolerance.
2. **`Rollout`**: one module that is `(params, state0, actions) -> returns` as a
   single `Rune.scan`, with §4.7's semantics as masks, no host branches, no
   `Step.run`. *Gate*: its return equals `Evaluate.episode`'s on ~10 levels of
   `s`, float64, to `1e-6` — the same kind of agreement test `test_compiled.ml`
   uses for the compiled step.
3. **Gradients of the return through the policy.** An RNN policy (Kaun or plain
   Nx) whose action is a function of the observation and its carry, inside the
   rollout, differentiated w.r.t. the policy's parameters. *Gate*: a central
   difference table on a corpus of levels, with the relative error **stated per
   level** and the levels where a contact event fires marked as such rather than
   averaged away.
4. **`jit` and `vmap`.** `Rune.jit (Rune.grad ...)` for one rollout, then
   `Rune.jit (Rune.vmap (Rune.grad ...))` for a batch, with the parameters as
   arguments (§4.6). *Gate*: compile time and peak memory at `T = 50, B = 8`,
   quoted as ranges, plus agreement with the eager gradient to `1e-6`.
5. **SOFO.** Per-example gradients and the GGN-vector product on a toy RNN.
   *Gate*: SOFO trains a one-layer RNN to `solve_rate = 1` on a single `s` level
   — a number `Metrics` already reports, so the prototype is measured with the
   package's own metric.
6. **Device.** `jit (grad (vmap ...))` on `gfx1201` (§`plan.md` §8's table says
   what the card does for a plain step). *Gate*: the gradient of a 50-step,
   64-lane rollout on the card, and agreement with the host to float32
   precision. Note that the card is launch-bound at one lane and only pays at
   ≳ 64, so a per-lane comparison at 1 is not informative.

## 6. Acceptance, stated as numbers

Adapted from what M8 once asked for, because they are still the right tests:

- `d(return)/d(dense_reward_scale)` against a central difference, on a smooth
  world;
- `d(return)/d(gravity)` on a falling body against the closed form
  (`T·dt²·…`), which needs no finite difference at all;
- if the pixel path ever lands, `d(pixel)/d(gravity)` on a smooth world to
  `1e-4`, and `d(pixel)/d(role colour)` equal to the covered-pixel mask — the
  second tests the compositing order rather than the calculus;
- and, throughout, **accuracy stated on a corpus, not on the world that looks
  smoothest**. A single world's gradient will look exact and a contact-rich one
  will not; the note that reports the first and not the second is the failure
  mode this whole document exists to prevent.

## 7. Do not

- Do not put `Step.run` (the compiled step) in the differentiable path: it is a
  `Rune.jit`, and a jitted program is not a traced one.
- Do not mask a NaN derivative with `where`; `0 × NaN` is still NaN. Fix the
  argument domain instead.
- Do not introduce a second physics path for training. The Euler step, the
  sequential sweeps, the batched Jacobi inside them and the friction clamp are
  behaviour; a "differentiable but slightly different" engine would make a
  policy that trains on a world the package does not ship.
- Do not claim differentiability of the *level construction*, the samplers or
  the renderer's glyph set without the same evidence; they are host code.
- Do not measure a gradient's cost without `Rune.reset_jit_stats`/timing around
  a *compiled* program; the eager numbers above are a prototype's, not a
  training loop's.
