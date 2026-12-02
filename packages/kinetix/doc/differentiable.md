# The differentiable path

**Status: implemented in `kinetix`; SOFO policy training lives in a project
repository.** This document records the singular sites that blocked
differentiation, how each was fixed, the design of `Kinetix.Rollout` and the
per-step loss signals for `Sofo`, the smooth domain of the engine's derivative,
and the measured accuracy and throughput on CPU and `gfx1201`.

Read this with [`plan.md`](plan.md) §M9 and [`log.md`](log.md) §M9.

## 1. How SOFO couples to a Kinetix rollout

`packages/sofo` computes a sketch in **batched forward mode** (`Rune.vmap`
around `Rune.jvp`, not reverse mode) and accumulates the sketched Gauss–Newton
matrix `Θᵀ Jᵀ H J Θ` only from convex little losses marked with
`Sofo.observe`, `Sofo.mse` or `Sofo.sse`. Differentiating a plain negated
episode return gives the sketched gradient `c` and a zero `ggn`.

Training a recurrent policy with SOFO therefore wants:

1. **One joint `Rune.scan`** stepping `(env_carry, policy_carry)` together over
   `horizon` steps, with `(params, state0, init_policy)` as explicit arguments
   so an enclosing `Rune.vmap` batches the trials inside the loss (a `vmap`
   *around* `Sofo.sketch` is unsupported; a `vmap` *inside* the loss is the
   intended shape);
2. **Smooth per-step predictions** on every step of that scan, marked with
   `Sofo.mse`:
   - `Rollout.Outcome.goal_offset` (`[2]`, mean `pos_agent - pos_goal` from
     `Reward.goal_offset`): linear in positions, so `Sofo.mse ~target:0` gives
     the full-rank `2 × 2` Hessian in `(x, y)` instead of the rank-1 projection
     along the line of sight that differentiating the scalar `Reward.distance`
     gives;
   - `Action.channels` (`[MB + TB]`, clamped continuous drives) or
     `Rollout.Outcome.effort` (`[J + T]`, active controllable actuator drives):
     penalising `Action.channels` keeps unbound policy channels conditioned in
     the sketched GGN;
   - `Rollout.Outcome.alive` (`0-d`, `1.` on steps of the episode including its
     terminal step, `0.` after termination), passed as `~w` (`Sofo.mse`
     detaches `w` internally).

The same `Rollout.scan` function differentiates in reverse mode
(`Rune.value_and_grad`) with inert marks, and supports `~remat:true` on the
environment step when reverse mode runs over long horizons.

## 2. Singularities found and fixed

Auditing `packages/kinetix/lib/` against Rune's elementwise forward and
transpose rules (`Scalar.unary_tangent`, `Scalar.binary_tangent`,
`Scalar.transpose`) exposed six singular sites — several of which survive
forward mode under `Nx.where` and still poison reverse mode because transposing
`t * (0.5 / 0)` or `t * (0 / 0)` multiplies a zero cotangent by `Inf` or `NaN`:

1. **`Vec2.normalize` at zero (`lib/vec2.ml`).** A world at rest has zero
   relative velocity across every joint on its first solver sweep, and `~1e-16`
   rounding dust on later sweeps. Regularised as
   `v / max (norm v, Vec2.normalize_eps)` with `normalize_eps = 1e-6`: exact to
   the last bit for `|v| >= 1e-6` (every active edge normal and shape offset)
   and linear with Jacobian `(1 / 1e-6) I` inside `|v| < 1e-6`.
2. **`Vec2.norm` and `Vec2.hypot` at zero (`lib/vec2.ml`).** Wrapped in a
   double-`where` around `Nx.sqrt` (`where pos (sqrt (where pos s 1.)) 0.`):
   the inner select keeps `sqrt`'s operand positive on inactive and coincident
   lanes in both forward and reverse mode, while the outer select preserves
   exact `0.` at the origin (which `Pixel.convex_coverage`'s `length > 0.` gate
   relies on).
3. **`Collision.polygon_polygon`'s `atan2` on inactive pairs
   (`lib/collision.ml`).** Inactive polygon slots have `ref0 = ref1 = (0, 0)`,
   where `atan2 0 0` is `0` with derivative `0 / 0 = NaN` in reverse mode.
   Sending `(0, 0)` to `(0, 1)` preserves the zero angle and makes both forward
   and reverse derivatives finite.
4. **Contact friction `mu` (`lib/solver.ml`) and pixel disc distance
   (`lib/pixel.ml`).** Replaced raw `Nx.sqrt (a² + b²)` with `Vec2.hypot a b`,
   removing `sqrt 0` on inactive/frictionless pairs (`d/d(base_friction)`) and
   on circles or joints whose centre lands on an integer pixel coordinate.
5. **Zero-slot denominators in `Body.recompute_mass` (`lib/body.ml`) and
   `Step.motors` (`lib/step.ml`).** Guarded `n_vertices` (zero on circle slots)
   and `motor_joint_limit` with `Vec2.zero_to_one`.
6. **Manifold slot-axis broadcast bug (`lib/reward.ml`,
   `lib/observation.ml`).** Every `Contact.Manifold.m` has shape
   `[num_pairs; slots]` (`slots = 1` for `Circle_polygon` and `Circle_circle`).
   `Reward.counts` and `Observation.attention` reduced axis `1` only on
   `Polygon_polygon` and left `[ncr; 1]` on circle pairs, which outer-producted
   against `[ncr]` role masks in `Reward` (causing any circle-floor contact to
   falsely trigger distant polygon goals/hazards) and raised in `Observation`'s
   `Nx.scatter`. Both now reduce axis `1` uniformly across all three pair kinds.

## 3. Domain of the derivative

`Rollout` uses the exact `Step.step` physics — there is no second physics path.
Consequently:

- **Smooth region:** fixed active contact set, distinct shape centres, joint
  angles away from hard limits, motor drives away from exact `0.` (Jax2D's
  `action <> 0.` freewheel gate) and continuous actions inside `(-1, 1)` /
  `(0, 1)`.
- **Zero / piecewise-constant boundaries:** contact activation (`active`), SAT
  separating-axis argmax, reference/incident face selection, the second polygon
  manifold gate, Coulomb friction clamping, joint-limit clamping, and episode
  termination (`done_`, `alive`). Across a perturbation `±h` that flips one of
  these discrete choices, the exact derivative is the subgradient of the smooth
  branch on one side, not the secant across the jump.

## 4. `Rollout` structure

`Kinetix.Rollout` provides:

- `Carry.t` (`state`, `alive`, `returns`, `length`, `solved`, `goal_distance`)
  and `Outcome.t` (`reward`, `done_`, `alive`, `solved`, `distance`,
  `goal_offset`, `effort`), both `[@@deriving ptree]`;
- `step` / `step_control`: one differentiable environment step over `Step.step`,
  with `window` expressed as a `Rune.scan` of length `frame_skip` (so
  `Step.step` is traced and differentiated once per step rather than
  `frame_skip` times), absorbing on `done_` by default or auto-resetting when
  `~reset:fresh` is given;
- `actions`: open-loop `Rune.scan` over `[horizon; ...]` actions, agreeing with
  `Kinetix_eval.Evaluate.episode` across all 10 levels of `s` at `float64` to
  `1e-15`;
- `scan`: closed-loop joint `Rune.scan` stepping `(Carry.c, 'c)` with a user
  policy `state -> 'c -> 'c * action` and per-step output map
  `Outcome.o -> action -> 'y`, with optional `~remat:true` around the
  environment transition.

`Observation` additionally exposes `Observation.ptree ()`, `Entity.ptree ()`,
and the direct encoders `flat`, `padded`, `entity` and `blind`.

## 5. Corpus central-difference accuracy

`dune exec packages/kinetix/bench/grad.exe -- --corpus` (`float64`, `horizon =
20`, `10` solver sweeps, `frame_skip = 2`, central-difference step `h = 1e-6`
along a unit random RNN parameter direction `u`):

| level | `jvp` | central diff | abs err | rel err | `\|jvp - grad·u\|` | contacts |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s/h0_weak_thrust` | `-6.232145e-02` | `-6.232145e-02` | `4.28e-10` | `6.87e-09` | `6.94e-18` | fixed |
| `s/h1_thrust_over_ball` | `+7.516336e-03` | `+7.516336e-03` | `8.22e-10` | `1.09e-07` | `3.04e-17` | fixed |
| `s/h2_one_wheel_car` | `-2.592528e-04` | `-2.592495e-04` | `3.32e-09` | `1.28e-05` | `3.31e-18` | fixed |
| `s/h3_point_the_thruster` | `-7.261290e-06` | `-7.261136e-06` | `1.53e-10` | `2.11e-05` | `2.13e-19` | fixed |
| `s/h4_thrust_aim` | `-3.202509e-03` | `-3.202508e-03` | `6.17e-10` | `1.93e-07` | `8.67e-19` | fixed |
| `s/h5_rotate_fall` | `+1.615197e-06` | `+1.605827e-06` | `9.37e-09` | `5.80e-03` | `2.50e-17` | fixed |
| `s/h6_unicycle_right` | `+3.620521e-03` | `+3.620523e-03` | `2.27e-09` | `6.27e-07` | `4.34e-18` | fixed |
| `s/h7_unicycle_left` | `-2.803144e-03` | `-2.803140e-03` | `3.09e-09` | `1.10e-06` | `1.73e-18` | fixed |
| `s/h8_unicycle_balance` | `+5.559019e-03` | `+5.559020e-03` | `9.08e-10` | `1.63e-07` | `1.73e-18` | fixed |
| `s/h9_explode_then_thrust_over` | `-7.163649e-02` | `-7.163649e-02` | `1.43e-09` | `2.00e-08` | `5.55e-17` | fixed |

Forward mode (`Rune.jvp`) and reverse mode (`Rune.value_and_grad`) agree to
`2.1e-19`–`5.6e-17` on all 10 levels, and absolute finite-difference error is
below `1e-8` on every level (`s/h5_rotate_fall`'s `5.8e-3` relative error is
`9.37e-9` absolute on a `~15` primal loss whose goal bodies have not yet been
struck by step 20, so only the `1e-2` control penalty varies).

Closed-form checks (`test/test_rollout.ml`) verify `d(goal_distance)/d(g_y)`
and `d(returns)/d(g_y)` against `dt² m(m+1)/2` and
`d(returns)/d(dense_reward_scale)` against `d_first - d_last` to `1e-11`.

## 6. Compiled CPU and GPU performance

`packages/kinetix/bench/grad.ml`, `float32`, 16-unit RNN policy, `k = 16` SOFO
tangent directions (`Sofo.Optim.sketch_jit` with Newton–Schulz whitening), 10
solver sweeps, `frame_skip = 2`:

### `s` (`s/h2_one_wheel_car`, `horizon = 50`)

| device | lanes | `grad` cold compile | `grad` replay | `grad` / step-world | `sofo` (`k=16`) cold compile | `sofo` replay | `sofo` / step-world |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | 1 | 14.9 s | 137 ms | 2 740 µs | 7.4 s | 77 ms | 1 537 µs |
| cpu | 8 | 16.2 s | 236 ms | 589 µs | 9.0 s | 438 ms | 1 095 µs |
| cpu | 64 | 17.5 s | 1 240 ms | 387 µs | 11.2 s | 2 294 ms | 717 µs |
| `gfx1201` | 1 | 17.6 s | 590 ms | 11 809 µs | 8.2 s | 361 ms | 7 226 µs |
| `gfx1201` | 8 | 18.9 s | 642 ms | 1 604 µs | 9.2 s | 410 ms | 1 026 µs |
| `gfx1201` | 64 | 19.6 s | **998 ms** | **312 µs** | 9.6 s | **398 ms** | **124 µs** |

(With a warm kernel cache, compile is 2.4–3.5 s for `grad` and 0.8–3.1 s for
`sofo`.)

At 64 lanes and 50 steps, host and `gfx1201` agree to `1.10e-6` relative over
all 2 614 RNN gradient entries, `4.90e-7` relative on `sofo`'s `c` (`k = 16`),
and `6.13e-7` relative on the `16 × 16` `ggn`.

### `l` (`l/h2_car_ramp`, `horizon = 20`)

| device | lanes | `grad` cold compile | `grad` replay | `grad` / step-world | `sofo` (`k=16`) cold compile | `sofo` replay | `sofo` / step-world |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | 64 | 21.1 s | 1 910 ms | 1 492 µs | 14.7 s | 4 060 ms | 3 172 µs |
| `gfx1201` | 64 | 23.6 s | **1 559 ms** | **1 218 µs** | 11.9 s | **676 ms** | **528 µs** |

On the GPU at 64 worlds, a 16-tangent forward-mode SOFO sketch (`64 × 16 = 1 024`
concurrent world-tangent lanes) is **2.3–2.5× faster** than a single
reverse-mode gradient pass on the same batch, because forward mode avoids
reverse-scan cotangent storage and scatters.
