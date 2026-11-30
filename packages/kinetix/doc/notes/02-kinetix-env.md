# Spec 02 — Kinetix environment layer (reimplementation in OCaml)

> **Provenance.** Derived by reading the reference sources
> ([FLAIROx/Kinetix](https://github.com/FlairOx/Kinetix),
> [MichaelTMatthews/Jax2D](https://github.com/MichaelTMatthews/Jax2D), both
> MIT licensed); code excerpts are the reference's, quoted to pin a semantic.
> Jax2D is the engine Kinetix embeds; the note describes it as it behaves when
> called from Kinetix. This note is the specification this port is written
> against — see `doc/plan.md` §4.

Source of truth: Kinetix (which vendors Jax2D as its physics engine).
Every statement below was read from the code; short excerpts are quoted verbatim. Where the code
disagrees with the prose docs (`docs/README.md`) the code wins — the disagreements are called out.

Files covered: `kinetix/environment/env.py`, `env_state.py`, `spaces.py`, `utils.py`,
`wrappers.py`, `data/data_utils.py`, `data/expanding_utils.py`, plus the renderers that define
observation layouts (`kinetix/render/renderer_symbolic_common.py`, `renderer_symbolic_flat.py`,
`renderer_symbolic_entity.py`, `renderer_pixels.py`) and the jax2d types/engine that the env
embeds (`jax2d/sim_state.py`, `jax2d/engine.py`, `jax2d/joint.py`), and the tests in
`test/`.

Notation: `P = num_polygons`, `C = num_circles`, `J = num_joints`, `T = num_thrusters`,
`SF = num_static_fixated_polys`, `V = max_polygon_vertices`, `N = P + C` (number of shapes),
`MB = num_motor_bindings`, `TB = num_thruster_bindings`.
Defaults: `P=C=J=T=12`, `SF=4`, `V=4`, `MB=4`, `TB=2`, `N=24`.

---

## 0. Conventions used in this document

* All floating point is IEEE-754 **binary32** unless stated otherwise (`jnp` default `f32`).
* "int" = signed 32-bit, "bool" = 1 byte (JAX `bool_`).
* A `@struct.dataclass` (flax) is a frozen record with `.replace(...)`; in OCaml these are plain
  immutable records. `x.at[i].set(v)` is `x[i] <- v` on a copy.
* `jnp` broadcasting rules are NumPy's. Array literals written as python ints become `f32` when
  combined with `f32` (`weak typing`).
* Layouts are always **row-major C order** when flattened (`arr.reshape(-1)` /
  `arr.flatten()`), i.e. for a block of shape `(n, k)` the flat slice is
  `row0[0..k-1], row1[0..k-1], ...`.
* Nothing in `step` consumes the PRNG except the reset function (§3.1); the transition itself is
  a pure function of `(state, action, env_params, static_env_params)`.

---

## 1. Data model

### 1.1 `StaticEnvParams` — compile-time (static) parameters

`@struct.dataclass class StaticEnvParams(StaticSimParams)` — `kinetix/environment/env_state.py`.
All of these are used as *static* (shape/loop-count determining) values: every array shape in the
env, every `lax.scan` length and every `jnp.arange` bound derives from them. In OCaml they are
module-level constants / type-level parameters, never runtime values.

Inherited from `jax2d.sim_state.StaticSimParams`:

| field | type | default | role |
|---|---|---|---|
| `num_polygons` | int | 12 | `P`, number of polygon slots |
| `num_circles` | int | 12 | `C` |
| `num_joints` | int | 12 | `J` |
| `num_thrusters` | int | 12 | `T` |
| `max_polygon_vertices` | int | 4 | `V`, 2nd dim of `vertices`; also vertex padding width |
| `num_solver_iterations` | int | 10 | physics solver iterations |
| `solver_batch_size` | int | 16 | physics manifold batch size |
| `do_warm_starting` | bool | True | physics warm starting |
| `num_static_fixated_polys` | int | 4 | `SF`: polygons `0..SF-1` are the floor/walls/ceiling fixture slots |

Defined by Kinetix:

| field | type | default | role |
|---|---|---|---|
| `screen_dim` | (int, int) | (500, 500) | pixel renderer screen `(w, h)` |
| `downscale` | int | 4 | pixel renderer downscale factor |
| `frame_skip` | int | 1 | physics substeps per `env.step` (configs use 2) |
| `max_shape_size` | int | 2 | world-unit half-extent used by the pixel renderer patches |
| `num_motor_bindings` | int | 4 | `MB`, number of distinct motor "colours" |
| `num_thruster_bindings` | int | 2 | `TB`, number of distinct thruster "colours" |

`__hash__` = hash of `tuple(sorted({field: value}))` over `dataclasses.fields`; `__eq__` is the
flax/dataclass default. (Hashability matters: the whole env is a `static_argnums=0` JIT argument.)

Presets (`kinetix/environment/utils.py::static_env_params_from_size`):

| size | P | C | J | T | MB | TB | frame_skip |
|---|---|---|---|---|---|---|---|
| s | 5 | 2 | 1 | 1 | 4 | 2 | 2 |
| m | 6 | 3 | 2 | 2 | 4 | 2 | 2 |
| l | 12 | 4 | 6 | 2 | 4 | 2 | 2 |

`static_env_params_from_size(size, return_dict=False)` starts from `StaticEnvParams()` and
replaces only the 6 listed fields plus `downscale=4`; everything else (screen_dim, max_shape_size,
V, SF, solver settings) keeps its default. With `return_dict=True` it returns
`(static_env_params, config_dict)` where `config_dict` is the same table minus the
`env_size_name` key. `size` must be one of `"s"`, `"m"`, `"l"` (assert).

### 1.2 `EnvParams` — dynamic parameters

`@struct.dataclass class EnvParams(SimParams)`. These are *runtime* values semantically, but note
the "used statically" column: several are baked into the observation renderer closure at
env-construction time, so an OCaml implementation can treat them as construction-time constants
per observation variant.

Inherited from `jax2d.sim_state.SimParams` (all consumed by the physics engine):

| field | type | default | note |
|---|---|---|---|
| `dt` | f32 | 1/60 | integrator step |
| `slop` | f32 | 0.01 | collision slop |
| `baumgarte_coefficient_joints_v` | f32 | 2.0 | |
| `baumgarte_coefficient_joints_p` | f32 | 0.7 | |
| `baumgarte_coefficient_fjoint_av` | f32 | 2.0 | |
| `baumgarte_coefficient_rjoint_limit_av` | f32 | 5.0 | |
| `baumgarte_coefficient_collision` | f32 | 0.2 | |
| `joint_stiffness` | f32 | 0.6 | |
| `clip_position` | f32 | 15 | state clamp (±) |
| `clip_velocity` | f32 | 100 | state clamp (±) |
| `clip_angular_velocity` | f32 | 50 | state clamp (±) |
| `base_motor_speed` | f32 | 6.0 | rad/s |
| `base_motor_power` | f32 | 900.0 | |
| `base_thruster_power` | f32 | 10.0 | |
| `motor_decay_coefficient` | f32 | 0.1 | |
| `motor_joint_limit` | f32 | 0.1 | rad |
| `base_friction` | f32 | 0.4 | |

Defined by Kinetix:

| field | type | default | dynamic? | note |
|---|---|---|---|---|
| `max_timesteps` | int | 256 | yes | episode length in **env steps**; also sizes `BlindObservations` one-hot (`max_timesteps+1`) |
| `pixels_per_unit` | int | 100 | no in practice | read only by the pixel renderer at construction (`ppud = pixels_per_unit // downscale`) |
| `dense_reward_scale` | f32 | 0.1 | yes | reward coefficient (configs use 0.2) |
| `num_shape_roles` | int | 4 | no in practice | width of the role one-hot in **every symbolic observation**; changing it changes the flat obs length |

`__hash__` = hash of the sorted field/value tuple; `__eq__` inherits `__hash__` comparison.

### 1.3 `EnvState`

`@struct.dataclass class EnvState(SimState)` — the whole dynamic state. One `EnvState` is one
level instance; envs are `vmap`/`pmap`-ed over it rather than batched internally.

Kinetix-specific fields (declaration order; shapes given per-level, i.e. no batch dim):

| field | shape | dtype | default (`create_empty_env`) |
|---|---|---|---|
| `thruster_bindings` | (T,) | int32 | zeros |
| `motor_bindings` | (J,) | int32 | zeros |
| `motor_auto` | (J,) | bool | zeros (false) |
| `polygon_shape_roles` | (P,) | int32 | zeros |
| `circle_shape_roles` | (C,) | int32 | zeros |
| `polygon_highlighted` | (P,) | bool | zeros (editor-only) |
| `circle_highlighted` | (C,) | bool | zeros (editor-only) |
| `polygon_densities` | (P,) | f32 | ones |
| `circle_densities` | (C,) | f32 | ones |
| `timestep` | () | int (weak python int → int32 inside jit) | 0 |
| `last_distance` | () | f32 | -1.0 |

Inherited from `SimState` (see spec 01 for the physics semantics; shapes are what matters here):

| field | shape | dtype |
|---|---|---|
| `polygon` (`RigidBody`) | `position (P,2) f32`, `rotation (P,) f32`, `velocity (P,2) f32`, `angular_velocity (P,) f32`, `inverse_mass (P,) f32`, `inverse_inertia (P,) f32`, `friction (P,) f32`, `restitution (P,) f32`, `collision_mode (P,) int32`, `active (P,) bool`, `n_vertices (P,) int32`, `vertices (P,V,2) f32`, `radius (P,) f32` |
| `circle` (`RigidBody`) | same field set with `C` in place of `P` |
| `joint` (`Joint`) | `a_index (J,) int32`, `b_index (J,) int32`, `a_relative_pos (J,2) f32`, `b_relative_pos (J,2) f32`, `global_position (J,2) f32`, `active (J,) bool`, `acc_impulse (J,2) f32`, `acc_r_impulse (J,) f32`, `motor_speed (J,) f32`, `motor_power (J,) f32`, `motor_on (J,) bool`, `motor_has_joint_limits (J,) bool`, `min_rotation (J,) f32`, `max_rotation (J,) f32`, `is_fixed_joint (J,) bool`, `rotation (J,) f32` |
| `thruster` (`Thruster`) | `object_index (T,) int32`, `relative_position (T,2) f32`, `rotation (T,) f32`, `power (T,) f32`, `global_position (T,2) f32`, `active (T,) bool` |
| `collision_matrix` | `(N,N)` bool | derived |
| `acc_rr_manifolds` (`CollisionManifold`) | `normal (nrr,2,2) f32`, `penetration (nrr,2) f32`, `collision_point (nrr,2,2) f32`, `active (nrr,2) bool`, `acc_impulse_normal (nrr,2) f32`, `acc_impulse_tangent (nrr,2) f32`, `restitution_velocity_target (nrr,2) f32` |
| `acc_cr_manifolds` | `normal (ncr,2)`, `penetration (ncr,)`, `collision_point (ncr,2)`, `active (ncr,) bool`, impulses `(ncr,)` |
| `acc_cc_manifolds` | same as `acc_cr` with `ncc` |
| `gravity` | `(2,) f32` | `[0.0, -9.81]` |

Pytree flatten order (the order `jax.tree.flatten` visits leaves, used by the NaN reduce, the
auto-reset `select`, and `expand_env_state`'s leaf-wise comparison) is: the `SimState` fields in
declaration order (`polygon`, `circle`, `joint`, `thruster`, `collision_matrix`, `acc_rr_manifolds`,
`acc_cr_manifolds`, `acc_cc_manifolds`, `gravity`) followed by the Kinetix fields in the order
tabulated above. Within each dataclass the leaves follow field-declaration order.

Pair counts:

```
nrr = P*(P-1)/2 - SF*(SF-1)/2          # polygon-polygon, static fixtures excluded
ncr = P*C                              # circle-polygon
ncc = C*(C-1)/2                        # circle-circle
```

Pair index tables (`jax2d.engine.get_pairwise_interaction_indices`) are **fixed and ordered**, and
`compute_reward_info` relies on the manifold slots lining up with them:

* `circle_circle_pairs` `(ncc,2)`: all `(c1,c2)` with `c1 < c2`, iterating
  `for c1 in range(C): for c2 in range(C): if c1 < c2` → `(0,1),(0,2),...,(0,C-1),(1,2),...`.
* `circle_poly_pairs` `(ncr,2)`: `for c in range(C): for r in range(P)` → `(0,0),(0,1),...,(0,P-1),(1,0),...`.
* `poly_poly_pairs` `(nrr,2)`: `for r1 in range(P): for r2 in range(P)` keeping `r1 < r2` and
  dropping pairs where **both** indices are `< SF`.

`collision_matrix` (`jax2d.engine.calculate_collision_matrix`) starts as
`logical_not(eye(N, bool))` and then `lax.scan`s `J*J` times over `tile(arange(J), J)`,
propagating "these two shapes cannot collide" through active joints:

```
row = cm[a] & cm[b];  col = cm[:,b] & cm[:,a];  joint_collisions = row & col
# rows/cols a and b are each overwritten with joint_collisions
cm = select(joint.active, new_cm, cm)
```

(A joint is only ever resolved through shapes' two-body transitivity here; the exact algorithm is
in spec 01, but the *initial value* matters for `expand_env_state`, §9.)

### 1.4 Static vs dynamic summary

* **Static (shapes / loop counts / layout):** every field of `StaticEnvParams`; plus, *because they
  are captured by the renderer closures*, `EnvParams.pixels_per_unit` and `EnvParams.num_shape_roles`
  for observation layouts.
* **Dynamic (part of the transition function's runtime input):** `max_timesteps`,
  `dense_reward_scale`, and all the physics coefficients listed in §1.2.
* **State (carried):** everything in §1.3.

---

## 2. Env construction

`make_kinetix_env(action_type, observation_type, reset_fn, env_params=None,
static_env_params=None, auto_reset=True, create_dummy_env=False) -> KinetixEnv`.

* `env_params` defaults to `EnvParams()`, `static_env_params` to `StaticEnvParams()`.
* `action_type: ActionType` maps `CONTINUOUS→ContinuousActions`, `DISCRETE→DiscreteActions`,
  `MULTI_DISCRETE→MultiDiscreteActions`; anything else raises `ValueError`. The action object is
  then constructed with `(env_params, static_env_params)`.
* `observation_type: ObservationType` maps `PIXELS→PixelObservations`,
  `SYMBOLIC_FLAT→SymbolicObservations`, `SYMBOLIC_ENTITY→EntityObservations`,
  `SYMBOLIC_FLAT_PADDED→SymbolicPaddedObservations`; anything else raises `ValueError`.
  (`ObservationType.BLIND` exists and `BlindObservations` exists, but `make_kinetix_env` has **no**
  branch for it; BLIND is only reachable by constructing `KinetixEnv` directly.)
* `create_dummy_env=True` selects `KinetixDummyEnv` (§3.7).
* Enums: `ActionType {CONTINUOUS=0, DISCRETE=1, MULTI_DISCRETE=2}`,
  `ObservationType {PIXELS=0, SYMBOLIC_FLAT=1, SYMBOLIC_ENTITY=2, BLIND=3, SYMBOLIC_FLAT_PADDED=4}`,
  both with `from_string` maps `"continuous" / "discrete" / "multi_discrete"` and
  `"pixels" / "symbolic_flat" / "symbolic_entity" / "blind" / "symbolic_flat_padded"`.

`KinetixEnv.__init__(action_type, observation_type, static_env_params, reset_function=None,
physics_engine=None, auto_reset=True)` builds `PhysicsEngine(static_env_params)` if none given.

`__hash__` = `hash((hash(static_env_params), action_type.__class__.__name__,
observation_type.hash_key(), reset_function, auto_reset))`; `__eq__` compares hashes.
`KinetixDummyEnv` appends the literal `"dummy"` to that tuple.
`KinetixObservation.hash_key()` returns `self.__class__.__name__`, overridden in
`EntityObservations` to `(class name, ignore_mask)` — see `test/test_env_hash.py`, which asserts
that two envs differing only in `ignore_mask` must hash differently (otherwise a jitted trace is
silently reused).

---

## 3. The episode loop

### 3.1 `reset`

```python
def reset_env(self, rng, env_params, override_reset_state: EnvState):
    rng, _rng_reset = jax.random.split(rng, 2)
    if override_reset_state is not None:
        env_state = override_reset_state
    elif self.reset_function is not None:
        env_state = self.reset_function(_rng_reset)
    else:
        raise NotImplementedError("No reset function provided")
    return self.get_obs(env_state), env_state
```

* `override_reset_state` wins over `reset_function`.
* `env_params` is unused by `reset_env`.
* The reset function's contract is `PRNGKey -> EnvState` (it is a *level sampler*; e.g.
  `ued.make_reset_fn_sample_kinetix_level`). Kinetix does not normalise or post-process the state
  it returns.
* `reset(key, env_params=None, override_reset_state=None)` is `jax.jit(..., static_argnums=(0,))`
  and just forwards.
* Note both `reset` and `reset_env` return `(obs, state)`; there is **no** `info` on reset.

### 3.2 `step` and auto-reset

```python
key, key_reset = jax.random.split(key)
obs_st, state_st, reward, done, info = self.step_env(key, state, action, env_params)
if self.auto_reset:
    obs_re, state_re = self.reset_env(key_reset, env_params, override_reset_state=override_reset_state)
    state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), state_re, state_st)
    obs   = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), obs_re, obs_st)
else:
    obs, state = obs_st, state_st
return obs, state, reward, done, info
```

Semantics to reproduce exactly:

* The reset function is evaluated on **every** step (it is jitted, so it is cheap-ish but not free);
  its result is used only when `done` is true. In OCaml one may guard the call with `if done`, but
  the value must be bit-identical to the eager computation, so the reset function must be pure in
  `(key, override_reset_state)` — it is.
* The selection is element-wise over the env-state leaves and observation leaves with a *scalar*
  bool predicate. `reward`, `done`, `info` are **not** reset: the caller observes the terminal
  reward for the step in which the episode ended.
* `done` is `True` ⇒ returned state has `timestep == 0` (assuming the reset function returns a
  state built by `create_empty_env`/`scene` helpers), `last_distance == -1.0`.
* `auto_reset=False` leaves the terminal state in place and the caller must reset.
* `override_reset_state` is forwarded to `reset_env`; `LogWrapper` additionally unwraps a
  `LogEnvState` before forwarding (§8).

### 3.3 `engine_step` — frame skip and reward reduction

```python
def _single_step(env_state, unused):
    env_state, mfolds = self.physics_engine.step(env_state, env_params, action_to_perform)
    reward, info   = self.compute_reward_info(env_state, mfolds)
    done           = reward != 0
    return env_state, (reward, done, info)

env_state, (rewards, dones, infos) = jax.lax.scan(
    _single_step, env_state, xs=None, length=self.static_env_params.frame_skip)
env_state = env_state.replace(timestep=env_state.timestep + 1)

has_at_least_one_done = dones.sum() > 0
first_done_index      = dones.argmax()
reward = jax.lax.select(has_at_least_one_done, rewards[first_done_index], rewards.sum())
done = has_at_least_one_done | jax.tree.reduce(
    jnp.logical_or, jax.tree.map(lambda x: jnp.isnan(x).any(), env_state), False)
done |= env_state.timestep >= env_params.max_timesteps

info = jax.tree.map(lambda x: jax.lax.select(has_at_least_one_done, x[first_done_index], x[-1]), infos)
```

Order of operations, precisely:

1. `action_to_perform` is computed **once** per env step (outside the scan) and reused for all
   `frame_skip` substeps. It has length `J + T` (the physics engine asserts that shape).
2. `frame_skip` physics substeps are simulated; there is **no early exit** — all substeps run even
   if one of them terminal.
3. Per substep the sparse reward is computed from the manifolds of *that* substep and
   `done_sub = (reward_sub != 0)`.
4. After the scan, `timestep += 1` — **once per env step**, not per substep.
5. `has_at_least_one_done = sum(dones) > 0`; `first_done_index = argmax(dones)` (0 if all false).
6. Reward reduction: if any substep was terminal, take the reward of the **first** terminal
   substep; otherwise take `rewards.sum()`. Since all nonzero rewards imply `done_sub` (step 3) and
   rewards are in `{-1,0,+1}`, the "no done" branch is always exactly `0.0`. The comment in the
   source explains why not `rewards.max()`: *"The rewards.max() has a problem if the first step has
   a reward of -1 and the second of 0.0"*.
7. `done` = (any substep terminal) **OR** (any float leaf of the post-window state is NaN) **OR**
   (`timestep >= max_timesteps`, using the already-incremented timestep).
8. `info` is per-key: the value at `first_done_index` if any substep was terminal, else the value
   of the **last** substep (`infos[-1]`).

Consequences to preserve:

* A NaN anywhere in the state ends the episode with the sparse reward of the window (usually 0),
  then `last_distance` is set to `-1` and the dense term is skipped.
* `done` is a scalar `bool` array (weakly typed); use a plain `bool` in OCaml.
* Reward clipping: none.

### 3.4 `frame_skip`, `max_timesteps`, timestep accounting

* Total physics substeps per episode ≈ `max_timesteps * frame_skip` (256 * 2 = 512 with defaults
  and the `s/m/l` presets).
* `timestep` is incremented exactly once per `env.step`; the episode terminates on the step where
  the incremented value reaches `>= max_timesteps`, i.e. the last valid timestep is
  `max_timesteps - 1` and exactly `max_timesteps` steps are executed per episode.
* `timestep` is *not* used by observations except `BlindObservations` (§6.6).
* `env_state.timestep` is also `+= 1` inside `LogWrapper` in its own counter (`LogEnvState.timestep`) —
  see §8; the two are independent.

### 3.5 NaN handling

The only NaN policy in the env layer:

* `done |= any(isnan(leaf).any() for leaf in flatten(env_state))` — applied to the state after the
  frame-skip window, starting from `False` as the reduce initialiser. Integer and bool leaves
  contribute `False` (`jnp.isnan` on them is `False`). This includes `last_distance` (which is
  `-1.0` or a finite distance by construction) and the collision manifolds.
* Observations sanitise NaNs themselves: symbolic/padded/entity `nan_to_num`; pixels do not.
* The dense reward is `nan_to_num`ed (§4.4); the sparse reward is not.

### 3.6 Return values of `step_env`

`KinetixEnv.step_env(rng, state, action, env_params)` =
`self.engine_step(state, self.action_type.process_action(action, state, static_env_params), env_params)`.
`engine_step` returns

```python
(jax.lax.stop_gradient(self.get_obs(env_state)),
 jax.lax.stop_gradient(env_state),
 reward, done, info)
```

`stop_gradient` is a no-op for a value-semantics implementation.

### 3.7 `KinetixDummyEnv`

Same constructor surface, but:

* `step_env` returns `(obs, state, 0.0, False, {"GoalR": False, "distance": 0.0})` without
  touching the physics engine — used to make traces compile fast.
* `reset_env` uses `create_empty_env(static_env_params)` instead of `reset_function`, and — note
  the asymmetry — it raises `NotImplementedError` when `reset_function is None` **and**
  `override_reset_state is None`, i.e. the condition is on `self.reset_function`, not on the
  chosen branch.
* Hash includes `"dummy"`.

---

## 4. Reward and `info`

### 4.1 Roles

`polygon_shape_roles` / `circle_shape_roles` are per-shape ints in `[0, num_shape_roles)` =
`[0,4)`. Meaning (from `renderer_pixels.py::ROLE_COLOURS` and the UED level distributions):

| role | meaning | pixel colour |
|---|---|---|
| 0 | none / neutral (floor, walls, generic shapes) | grey `[160,160,160]` |
| 1 | the agent body ("the ball"), green | `[0,204,0]` |
| 2 | goal | `[0,102,204]` |
| 3 | death / hazard | `[255,102,102]` |

Everything in the reward is keyed off the **product** of two roles, with roles first multiplied by
`active`:

```python
rs = state.polygon_shape_roles * state.polygon.active
cs = state.circle_shape_roles   * state.circle.active
...
reward += ((r1 * r2 == 2) * get_active(manifolds[0])).sum()        # polygon-polygon
reward += ((c1 * r2 == 2) * get_active(manifolds[1])).sum()        # circle-polygon
reward += ((c1 * c2 == 2) * get_active(manifolds[2])).sum()        # circle-circle
negative_reward += ((... == 3) * get_active(...)).sum()            # same three blocks
```

So the pairs that count are **{1,2}** (product 2) and **{1,3}** (product 3). role 2 vs role 2
(product 4), role 3 vs 3 (9), 1 vs 1 (1), 2 vs 3 (6) and anything with role 0 (product 0) are
ignored. In words: *the agent body (role 1) touching a goal (role 2) is a win; the agent body
touching a hazard (role 3) is a loss*. Roles are symmetric — the code never looks at which side of
the pair is the agent.

`active` is enforced twice: once through `role * active` (inactive shapes get role 0 → product 0),
and again inside the manifold generation (`a.active & b.active & should_collide(a,b)` where
`should_collide` consults `collision_matrix`).

### 4.2 Contact → reward

`get_active(manifold) = manifold.active`. `manifold.active` is the geometric overlap flag produced
by manifold generation at the **start** of each physics substep (circle-circle: `dist < r1+r2`;
circle-polygon: closest-point distance `<= radius` or circle centre inside; polygon-polygon:
`is_colliding` of the SAT test), i.e. touching/overlapping, not impulse magnitude.

Then:

```python
reward = jax.lax.select(
    negative_reward > 0, -1.0,
    jax.lax.select(reward > 0, 1.0, 0.0))
info["GoalR"]  = reward > 0
info["distance"] = distance
```

* Counts (`reward`, `negative_reward`) are integer sums of *numbers of active manifolds*; the
  reduction to `{-1,0,+1}` happens only at the end, so multiple simultaneous contacts behave like
  one.
* **Hazard wins ties**: if both a goal pair and a hazard pair overlap in the same substep, reward is
  `-1.0`.
* `info["GoalR"]` is `reward > 0` (so it is `False` for `-1` and `0`); initialised as
  `{"GoalR": False}` before being overwritten.
* `info["distance"]` is always present (§4.3), even on terminal/NaN steps.

### 4.3 The distance term

```python
@jax.vmap
def dist_rr(idxa, idxb): return jnp.linalg.norm(state.polygon.position[idxa] - state.polygon.position[idxb])
@jax.vmap
def dist_cc(idxa, idxb): return jnp.linalg.norm(state.circle.position[idxa] - state.circle.position[idxb])
@jax.vmap
def dist_cr(idxa, idxb): return jnp.linalg.norm(state.circle.position[idxa] - state.polygon.position[idxb])

distance += ((r1 * r2 == 2) * dist_rr(poly_poly_pairs[:,0], poly_poly_pairs[:,1])).sum()
distance += ((c1 * r2 == 2) * dist_cr(circle_poly_pairs[:,0], circle_poly_pairs[:,1])).sum()
distance += ((c1 * c2 == 2) * dist_cc(circle_circle_pairs[:,0], circle_circle_pairs[:,1])).sum()
```

* Euclidean distance between **centroids** `position` (not surface distance, no radii/vertices),
  float32, `jnp.linalg.norm` = `sqrt(sum(x*x))`.
* Only role-product-2 pairs contribute (agent↔goal) — never role 3.
* `distance` is **summed** over all such pairs; with several goals/agents it is a sum of pairwise
  centroid distances. With no agent-goal pair in the level, `distance == 0` always, hence the dense
  reward is always 0.
* `distance` starts as integer `0` and accumulates f32 → the result is f32.

### 4.4 Dense reward and `last_distance`

```python
delta_dist = -(info["distance"] - env_state.last_distance) * env_params.dense_reward_scale
delta_dist = jnp.nan_to_num(delta_dist, nan=0.0, posinf=0.0, neginf=0.0)
reward = reward + jax.lax.select(
    (env_state.last_distance == -1) | (env_params.dense_reward_scale == 0.0), 0.0, delta_dist)
distance = jax.lax.select(done, -1.0, info["distance"])
env_state = env_state.replace(last_distance=distance)
```

* `last_distance` is read **before** it is updated, so it holds the distance of the previous env
  step's reported `info["distance"]`.
* Bookkeeping (single-step recurrence):
  * `create_empty_env` sets `last_distance = -1.0`, so the first step of every episode adds no dense
    reward; after it, `last_distance = info["distance"]` (or `-1.0` if that step was terminal).
  * `last_distance == -1.0` is the sentinel "no previous distance" (exact float compare).
  * If `done`, `last_distance` is reset to `-1.0` so the first step after auto-reset has no dense
    term. Note: this happens on the *terminal* step's state write, i.e. the state that the caller
    sees before the auto-reset select, and it is then discarded by the auto-reset.
  * `distance = select(done, -1.0, info["distance"])` — so a max-timesteps termination also clears
    it.
* Sign convention: reward is positive when the distance decreased
  (`-(d_t - d_{t-1}) * scale`); it is *not* clipped to `[-1,1]`, and it can be large if a shape
  teleports.
* `delta_dist` is `nan_to_num(nan=0, posinf=0, neginf=0)` **before** the select. Since
  `dense_reward_scale == 0` would also make `delta_dist` exactly `0`, that branch is redundant but
  harmless; NaN can only appear if `info["distance"]` is NaN, in which case `done` is already true
  and `last_distance` is set to `-1.0`.
* Final per-step reward = sparse `{-1,0,+1}` + dense term. No discounting, no scaling elsewhere.

### 4.5 `info`

Three keys are produced by the env:

| key | type | value |
|---|---|---|
| `GoalR` | bool | `reward_sub > 0` of the selected substep (`False` when no substep terminated) |
| `distance` | f32 | centroid-distance sum of §4.3 of the selected substep |

`LogWrapper` adds: `returned_episode_returns`, `returned_episode_lengths`, `returned_episode_solved`,
`timestep`, `returned_episode` (§8). `KinetixDummyEnv` returns `{"GoalR": False, "distance": 0.0}`.

---

## 5. Actions

### 5.1 The unified action vector

`KinetixAction.unified_action_space_size = MB + TB` (default 6). All three action types map their
raw action onto this vector, then expand it to the physics action vector of length `J + T` through
the state's bindings. `MB`/`TB` are the numbers of *distinct control channels* ("colours"), while
`J`/`T` are the numbers of *actual* joints/thrusters; several joints can share a binding.

Shared helpers (`kinetix/environment/utils.py`):

```python
def index_motor_actions(action, state, clip_min=None, clip_max=None):
    return jnp.clip(action[state.motor_bindings], clip_min, clip_max)      # (J,)

def index_thruster_actions(action, state, clip_min=None, clip_max=None):
    return jnp.clip(action[state.thruster_bindings], clip_min, clip_max)   # (T,)
```

`action[bindings]` is fancy-indexing: out-of-range binding values read out of bounds (JAX clamps,
so garbage/`NaN` from the pad region in practice); producers of levels must keep
`motor_bindings ∈ [0,MB)`, `thruster_bindings ∈ [0,TB)`.

Clip ranges: motors `[-1, 1]`, thrusters `[0, 1]`. Then, for **all three** action types:

```python
action_motor = jnp.where(state.motor_auto, jnp.ones_like(action_motor), action_motor)
action_to_perform = jnp.concatenate([action_motor, action_thruster], axis=0)   # (J+T,)
```

so a joint with `motor_auto[j] == True` always receives motor action `+1.0` regardless of the
agent's action (used for "auto-motorised" limbs), and the result is `f32`.

### 5.2 `CONTINUOUS`

* `action_space(env_params)` = `Box(low=-1*ones(MB+TB), high=+1*ones(MB+TB), shape=(MB+TB,), dtype=f32)`
  (default gymnax dtype f32), i.e. 6 dims with defaults.
* `process_action` = `convert_continuous_actions`:
  ```python
  action_motor    = clip(action[:MB][motor_bindings], -1, 1)
  action_thruster = clip(action[MB:][thruster_bindings], 0, 1)
  action_motor    = where(motor_auto, 1.0, action_motor)
  ```
  Note the slice boundary is `MB`, so the raw vector must be exactly `MB+TB` long.
* `noop_action()` = `zeros(MB+TB, f32)`.
* `random_action(rng)` = `uniform(-1, 1, (MB+TB,))` then `abs()` on the last `TB` entries so
  thrusters land in `[0,1]`.

### 5.3 `DISCRETE`

* `n_actions = MB*2 + 1 + TB` (default 11); `action_space` = `spaces.Discrete(n_actions)`.
* Encoding (0-d int):
  ```
  0 .. 2*MB-1        : joint channel i = a // 2, direction (a % 2) ? -1 : +1   (full power)
  2*MB               : no-op (all zeros)
  2*MB+1 .. 2*MB+TB  : thruster channel a - 2*MB - 1, value +1
  ```
* Implementation detail worth copying exactly (`convert_discrete_actions`):
  ```python
  which_idx = action // 2
  which_dir = action % 2
  actions = zeros(MB+TB).at[which_idx].set(which_dir * 2 - 1)
  actions = actions * (1 - (action >= MB*2))                       # no-op / thruster cases zeroed
  actions = jax.lax.select(action > MB*2,
                           actions.at[action - MB*2 - 1 + MB].set(1), actions)
  ```
  The writes need out-of-range-safe `.at[].set` (JAX drops out-of-bounds writes) because
  `which_idx = a//2` can reach `MB` for `a >= 2*MB`.
* After that the shared clip → `motor_auto` → concat path of §5.1 runs.
* `noop_action()` returns the *int* `MB*2` (not a vector).
* `random_action(rng)` = `randint(0, n_actions)`.

### 5.4 `MULTI_DISCRETE` (the default in the configs)

* `action_space` = `MultiDiscrete(n = 3*MB + 2*TB, number_of_dims_per_distribution)` where
  `number_of_dims_per_distribution = [3]*MB + [2]*TB` (int32, length `MB+TB` = 6);
  `shape = (MB+TB,) = (6,)`, `dtype = jnp.int_` (int32).
* **The action passed to `step` is a length-6 int vector**, each element a categorical index:
  motors `∈ {0,1,2}`, thrusters `∈ {0,1}`. (`n` is the *one-hot* size, 16.)
* Element mapping (`convert_multi_discrete_actions`):
  ```python
  motor:    act 0 -> 0.0,    1 -> +1.0,    2 -> -1.0     # lax.switch on [0,1,2]
  thruster: act == 0 -> 0.0, else -> 1.0
  ```
  then the shared `index_*` gather + clip + `motor_auto` + concat of §5.1.
* `noop_action()` = `zeros(MB+TB, int32)` (all-off).
* `random_action(rng)` = `randint(shape=(MB+TB,), minval=[0..], maxval=[3]*MB+[2]*TB)`.
* `MultiDiscrete.sample(rng)`: `floor(uniform(rng, shape)*number_of_dims_per_distribution)` as int32.
* `MultiDiscrete.contains(x)`: `logical_and(x >= 0, (x < number_of_dims_per_distribution).all())` —
  note the `.all()` is applied to the *second* conjunct only, so this is not a per-element check;
  reproduce as-is only if you need bug-compatibility of the space's `contains`.

### 5.5 `motor_auto` and the action mask

* `EnvState.motor_auto` `(J,) bool` — where true, that joint's motor input is forced to `+1.0`
  after the gather/clip (both in the discrete and continuous paths).
* "Action mask" has two distinct meanings in this code base; do not conflate them:
  1. **Valid-action mask** (`kinetix/data/bc_utils.py::get_valid_action_mask`): a `(MB+TB,)` bool
     mask over the *unified* action vector, computed from the state:
     ```
     for i in range(J): mask[:, motor_bindings[:,i]] |= joint.active[:,i] & ~joint.is_fixed_joint[:,i]
     for i in range(T): mask[:, MB + thruster_bindings[:,i]] |= thruster.active[:,i]
     ```
     Used by the behaviour-cloning code to mask logits. Pure function of the state; not used by
     `KinetixEnv` itself. `test/test_action_mask.py` pins a NumPy re-implementation against the JAX
     one (and asserts all-False when nothing is active, and fixed joints never enable a slot).
  2. **Attention mask** of the entity observation (§6.4), a `(4,N,N)` bool array.

### 5.6 What `motor_on` means

`motor_on` is a **`Joint` field** (`joint.motor_on (J,) bool`), *not* the same thing as
`motor_auto`:

* `motor_on[j] == False` ⇒ the joint's motor is inert: `jax2d.joint.apply_motor` requires
  `joint.motor_on` in its `should_resolve` predicate, so no torque is applied for any action.
* `motor_on[j] == True` ⇒ the motor applies `torque ∝ motor_power * tanh(av_target * 0.1)` where
  `av_target = b.angular_velocity - a.angular_velocity - motor_speed*motor_action*base_motor_speed`
  (full formula in spec 01 / `jax2d/joint.py`), gated also by joint/shape `active`,
  `motor_action != 0`, and `not is_fixed_joint`.
* `motor_auto[j]` is a Kinetix-level flag that overrides the *action* for that joint to `+1`;
  the motor still needs `motor_on` and `motor_power > 0` to do anything.
* Quirk: the engine computes a fifth per-joint value
  `max_speed = motor_speed*base_motor_speed*motor_on + (1-motor_on)*(-1)` and **never uses it**
  (dead code, `jax2d/engine.py:799`). Skip it.
* The pixel renderer colours joints by
  `JOINT_COLOURS[(motor_bindings + 1) * (joint.motor_on & ~joint.is_fixed_joint)]`, i.e. motors that
  are off/fixed render with colour index 0 (white) — this is how `motor_on` is visible in pixels.

---

## 6. Observations

All observation variants are pure functions of `EnvState` (plus construction-time constants).
`KinetixEnv.get_obs(state) = observation_type.get_obs(state)`.

### 6.1 Common symbolic feature builders

`renderer_symbolic_common.py`. Let `n_roles = env_params.num_shape_roles` (4).

**Base shape features — 16 columns (`12 + n_roles`):**

| col | field |
|---|---|
| 0,1 | `position[0], position[1]` |
| 2,3 | `velocity[0], velocity[1]` |
| 4 | `inverse_mass` |
| 5 | `inverse_inertia` |
| 6 | `density` (from `polygon_densities` / `circle_densities`, **not** from the body) |
| 7 | `tanh(angular_velocity / 10)` |
| 8..8+n_roles-1 | `one_hot(shape_role, n_roles)` |
| 8+n_roles | `sin(rotation)` |
| 9+n_roles | `cos(rotation)` |
| 10+n_roles | `friction` |
| 11+n_roles | `restitution` |

(`rotation` is *not* given directly, only `sin`/`cos`; `angular_velocity` only as a squashed tanh.)

**Circle row — 18 columns (16 + 2):** base, then

| 16 | `radius` |
| 17 | `1.0` (is-circle flag) |

**Polygon row — 26 columns (16 + 10):** base, then

| 16 | `0.0` (is-circle flag) |
| 17..24 | flattened local `vertices`, 4 × (x,y), row-major over the `V=4` vertex slots; slot `i` is the real vertex if `i < n_vertices` else `-1.0` (both components) |
| 25 | `1.0 if n_vertices <= 3 else 0.0` ("is triangle") |

**Joint row — 22 columns (`18 + MB`)** per *direction*; there are `2J` such rows (see below):

| col | field |
|---|---|
| 0 | `active * 1.0` |
| 1 | `is_fixed_joint * 1.0` |
| 2,3 | `from_pos` = relative position on the `from` body |
| 4,5 | `to_pos` = relative position on the `to` body |
| 6 | `sin(joint.rotation)` |
| 7 | `cos(joint.rotation)` |
| 8 | `motor_speed` |
| 9 | `motor_power` |
| 10 | `motor_on * 1.0` |
| 11 | `motor_has_joint_limits * 1.0` |
| 12..12+MB-1 | `one_hot(motor_bindings[j], MB)` |
| 16 | `sin(min_rotation) * has_limits` |
| 17 | `cos(min_rotation) * has_limits` |
| 18 | `sin(max_rotation) * has_limits` |
| 19 | `cos(max_rotation) * has_limits` |
| 20 | `(min_rotation - rotation) * has_limits` |
| 21 | `(max_rotation - rotation) * has_limits` |

with the *entire* `8..21` block multiplied by `(1.0 - is_fixed_joint)` — i.e. all motor/limit
features are zeroed for fixed joints. Column indices above assume `MB=4`; generally the block
width is `18 + MB` and the two limit groups shift with `MB`.

Direction encoding (`_create_1way_joint_features(direction)`, vmapped over `[False, True]`):

* `direction=False` (rows `0..J-1`): `from = b`, `to = a` — i.e.
  `from_pos = b_relative_pos`, `to_pos = a_relative_pos`.
* `direction=True` (rows `J..2J-1`): `from = a`, `to = b`.

**Thruster row — 8 columns (`6 + TB`):**

| col | field |
|---|---|
| 0 | `active * 1.0` |
| 1,2 | `relative_position` |
| 3..3+TB-1 | `one_hot(thruster_bindings[t], TB)` |
| 5 | `sin(rotation)` |
| 6 | `cos(rotation)` |
| 7 | `power` |

**Index/mask companions** (returned alongside, used by entity obs and for masking):

* `make_polygon_features` → `(features (P,26), mask = polygon.active (P,))`
* `make_circle_features` → `(features (C,18), mask = circle.active (C,))`
* `make_joint_features` → `(features (2J,22), indexes (2J,2) int32, mask (2J,) bool)` with
  ```
  indexes[0:J, 0]   = b_index,   indexes[0:J, 1]   = a_index
  indexes[J:2J, 0]  = a_index,   indexes[J:2J, 1]  = b_index
  both masked to 0 where the joint is inactive
  mask  = concat([joint.active, joint.active])
  ```
  `indexes` values are **global unified shape indices**: polygons `0..P-1`, circles `P..P+C-1`.
* `make_thruster_features` → `(features (T,8), indexes = thruster.object_index (T,) int32, mask = thruster.active (T,))`

### 6.2 `SYMBOLIC_FLAT` (`SymbolicObservations`)

Flat vector, length `L = (P-3)*26 + C*18 + J*(22 + 2N) + T*(8 + N) + 1`
(**1675** with all defaults).

Layout, in order (row-major flatten of each block):

1. **polygons** — rows kept by `mask_to_ignore_walls_ceiling`, shape `(P - (SF-1), 26)`:
   ```python
   mask = np.ones(P, dtype=bool)
   mask[np.array([i for i in range(1, SF)])] = False        # drops indices 1..SF-1
   ```
   With `SF=4` the kept polygon order is `[0, 4, 5, ..., P-1]` (`P-3` rows): floor (index 0) plus
   all non-fixture polygons. Walls/left/right/ceiling (indices 1,2,3) are dropped. Feature rows are
   zeroed where the polygon is inactive.
2. **circles** — `(C, 18)`, zeroed where inactive.
3. **joints** — `(J, 22 + 2N)`: the *first* direction block only (`rows 0..J-1`, i.e. `from=b,
   to=a`), column-concatenated with `one_hot(indexes[0:J,0], N)` then `one_hot(indexes[0:J,1], N)`
   (so `one_hot(b_index)` then `one_hot(a_index)`); zeroed where `joint.active` is false.
4. **thrusters** — `(T, 8 + N)`: thruster features concatenated with `one_hot(object_index, N)`;
   zeroed where inactive.
5. **gravity** — one scalar `state.gravity[1] / 10` (`-0.981` with default gravity), appended last.

Post-processing (exactly, in this order):

```python
obs = jnp.concatenate([... , jnp.array([state.gravity[1]]) / 10], axis=0)
obs = jnp.clip(obs, min=-10.0, max=10.0)     # only when clip=True (default for the env)
obs = jnp.nan_to_num(obs)                    # nan->0, +inf->f32 max, -inf->f32 min
```

There is **no** division by screen size or any other world→[0,1] normalisation in the symbolic
observations; the only normalisations are `tanh(ω/10)` and `gravity_y/10`, plus the `[-10,10]`
clip. `make_render_symbolic(env, static, padded=False, clip=True)` exposes `clip` for the inverse
renderer test only.

`observation_space` = `Box(-inf, +inf, (L,), f32)` with
`L = (P-3)*26 + C*18 + J*(22+2N) + T*(8+N) + 1`.
**Caveat:** those constants hard-code `n_roles=4`, `V=4`, `MB=4`, `TB=2`, `SF=4`. General widths are
`poly = (12+n_roles) + 2 + 2V`, `circle = (12+n_roles) + 2`, `joint = (18+MB) + 2N`,
`thruster = (6+TB) + N`. Only reproduce the hard-coded formula for default constants.

### 6.3 `SYMBOLIC_FLAT_PADDED` (`SymbolicPaddedObservations`)

Same feature computation as §6.2 (identical wall/ceiling filtering), but rows are stacked into a
2-D array instead of flattened, right-padded to a common width, and tag columns are appended:

```
W      = max(26, 18, 22 + 2N, 8 + N)                      # 70 with defaults
rows   = [ (P-(SF-1)) polygon rows | C circle rows | J joint rows | T thruster rows ]   # 45
each block padded with zeros on the right to (_, W)
object_types = [0]*(P-(SF-1)) + [1]*C + [2]*J + [3]*T     # 0=polygon 1=circle 2=joint 3=thruster
obs = concat([ padded_rows , one_hot(object_types, 4) , full((rows,1), gravity[1]/10) ], axis=1)
obs = clip(obs, -10, 10); obs = nan_to_num(obs)
```

Shape: `(rows, W + 5)` = `(45, 75)` with defaults. Note the padding happens *before* the type/gravity
columns, so the trailing 5 columns are always the 4-way type one-hot then gravity.

`SymbolicPaddedObservations` does **not** implement `observation_space`; it inherits the abstract
`KinetixObservation.observation_space`, which raises `NotImplementedError`. Anything that needs the
padded obs shape must compute it from `StaticEnvParams`.

### 6.4 `SYMBOLIC_ENTITY` (`EntityObservations`)

Returns an `EntityObservation` dataclass (a pytree of arrays, not a flat vector):

```python
@struct.dataclass
class EntityObservation:
    circles, polygons, joints, thrusters: jnp.ndarray
    circle_mask, polygon_mask, joint_mask, thruster_mask: jnp.ndarray
    attention_mask: jnp.ndarray            # None when ignore_mask=True
    joint_indexes, thruster_indexes: jnp.ndarray
```

Computation:

1. `state = jax.tree.map(jnp.nan_to_num, state)` — **the whole state is sanitised first** (all
   leaves, including ints/bools, where it is a no-op).
2. `poly_nodes = polygon features (P,26)` with **gravity appended** → `(P,27)`:
   `concat([nodes, zeros((P,1)) + gravity[1]/10], axis=-1)`.
3. `circle_nodes = (C,18)` + gravity → `(C,19)`.
4. `joints = joint features (2J,22)` — **no** gravity column, **no** masking, and **no** one-hot
   index columns (indices are carried in `joint_indexes`).
5. `thrusters = thruster features (T,8)` — same, no gravity, no index one-hot.
6. Masks: `polygon_mask = polygon.active (P,)`, `circle_mask (C,)`, `joint_mask (2J,)`
   (`concat([active, active])`), `thruster_mask (T,)`.
7. `joint_indexes (2J,2)` int32, `thruster_indexes (T,)` int32 = `thruster.object_index`.
8. `attention_mask (4, N, N)` bool, computed by `make_n_squared_mask(val)` with
   `val = concat([poly_mask, circle_mask])` `(N,)`:

```
A                = eye(N, bool)                                  # self-attention everywhere
full_mask        = A with the whole [0:N_shapes, 0:N_shapes] block set True   # (N_shapes == N)
multi_hop        = ~collision_matrix
one_hop[a,b]     = True for each joint pair (indexes[:,0], indexes[:,1]); one_hop[0,0] := False
collision_manifold[pairs[:,0], pairs[:,1]] = active            # per pair type:
      rect_rect  -> rr.active[...,0] | rr.active[...,1]
      circle_rect-> cr.active            (indices offset: circle side +P)
      circle_circle -> cc.active         (both indices +P)
channel 0 = full_mask, 1 = multi_hop, 2 = one_hop, 3 = collision_manifold
every channel &= val[:,None] & val[None,:]
```

   Pair tables for channel 3 come from `get_pairwise_interaction_indices` with the circle index
   offset by `P`. When `ignore_mask=True`, `attention_mask` is `None` (and the env hash changes,
   §2).

`observation_space` (gymnax `Dict`):

| key | shape | dtype | bounds |
|---|---|---|---|
| `circles` | (C, 19) | f32 | ±inf |
| `polygons` | (P, 27) | f32 | ±inf |
| `joints` | (2J, 22) | f32 | ±inf |
| `thrusters` | (T, 8) | f32 | ±inf |
| `circle_mask`, `polygon_mask`, `joint_mask`, `thruster_mask` | (C,), (P,), (2J,), (T,) | bool | 0..1 |
| `attention_mask` | (4, N, N) | bool | 0..1 |
| `joint_indexes` | (2J, 2) | int32 | 0 .. N-1 |
| `thruster_indexes` | (T,) | int32 | 0 .. N-1 |

With defaults: circles (12,19), polygons (12,27), joints (24,22), thrusters (12,8),
attention_mask (4,24,24).

Same constant caveat as §6.2: the hard-coded 19/27/22/8 assume `n_roles=4`, `V=4`, `MB=4`, `TB=2`.

### 6.5 `PIXELS`

`make_render_pixels_rl(env_params, static_params)` wraps the software renderer
(`renderer_pixels.py`) and returns

```python
PixelsObservation(image = render_fn(state) / 255.0,
                  global_info = jnp.array([state.gravity[1] / 10.0]))
```

* `image`: `(screen_h//downscale, screen_w//downscale, 3)` f32 in `[0,1]` — `(125,125,3)` with the
  defaults (`500//4`).
* `global_info`: `(1,)` f32, `gravity_y/10 = -0.981`.
* Rendering constants: `ppud = pixels_per_unit // downscale = 25`; the internal canvas is
  `(downscale_dim + 2*max_shape_size*ppud)` per axis `= 125+100 = 225`, and the output is
  `pixels[max_shape_size*ppud : -(max_shape_size*ppud)]` cropped on both axes (`crop = 50`) back to
  125×125. Background is white `(255,255,255)`, edges are drawn in black; shapes are drawn in
  `ROLE_COLOURS[role]` with a special-case `_get_colour` that returns grey `(80,80,80)` for
  immovable bodies (index `2*f + is_not_normal` over `[base, base, FIXATED, base*0.5]` with
  `f = (inverse_inertia == 0)`, `is_not_normal = (role != 0)`).
* The floor (polygon 0) is drawn separately as one big quad; polygons 0..SF-1 are *not* drawn as
  ordinary rectangles (`active.at[:SF].set(False)` for the rectangle pass). Joints use textures
  (`FJOINT_TEXTURE_6_RGBA` / `RJOINT_TEXTURE_6_RGBA`) when `downscale <= 2`; at `downscale == 4`
  (the default) `edge_thickness = 0` and `use_textures_for_joints = False`, so joints are drawn as
  plain circles. Thrusters are drawn with `THRUSTER_TEXTURE_16_RGBA` tinted by binding colour.
  Reproducing pixels is out of scope for a first OCaml port; the shapes above are what a shim needs.
* **Quirk:** `PixelObservations.observation_space` returns
  `Box(0.0, 1.0, (h//downscale, w//downscale, 3), f32)` — a single image — while `get_obs` returns a
  `(image, global_info)` record. The space is not consistent with the observation; the models
  consume `obs.image` and `obs.global_info` separately (`models/actor_critic.py:212`).

### 6.6 `BLIND` (`BlindObservations`)

`get_obs(state) = jax.nn.one_hot(state.timestep, env_params.max_timesteps + 1)` — a one-hot of the
timestep of length `max_timesteps + 1` = 257. No `observation_space` implementation
(`NotImplementedError`), and `make_kinetix_env` cannot construct it (§2).

### 6.7 Observation space summary

| type | `observation_space` | matches `get_obs`? |
|---|---|---|
| PIXELS | `Box(0,1, (h//ds, w//ds, 3))` | **no** — obs is `(image, global_info)` |
| SYMBOLIC_FLAT | `Box(-inf, inf, (L,))`, `L=1675` | yes (for default constants) |
| SYMBOLIC_FLAT_PADDED | raises `NotImplementedError` | — |
| SYMBOLIC_ENTITY | `Dict` of the table in §6.4 | yes (for default constants) |
| BLIND | raises `NotImplementedError` | — |

---

## 7. `utils.py` — state construction and mutation

### 7.1 `create_empty_env(static_env_params)` — the canonical initial state

`jax.jit(static_argnums=(0,))`; builds `jax2d.engine.create_empty_sim(static_env_params)` and wraps
it:

```python
sim_state = create_empty_sim(static_env_params)
return EnvState(timestep=0, last_distance=-1.0,
    thruster_bindings=zeros(T, int32), motor_bindings=zeros(J, int32),
    motor_auto=zeros(J, bool),
    polygon_shape_roles=zeros(P, int32), circle_shape_roles=zeros(C, int32),
    polygon_highlighted=zeros(P, bool), circle_highlighted=zeros(C, bool),
    polygon_densities=ones(P, f32), circle_densities=ones(C, f32),
    **sim_state.__dict__)
```

What `create_empty_sim(static_sim_params, add_floor=True, add_walls_and_ceiling=True,
scene_size=5, floor_offset=0.2)` produces (scene_size/floor_offset are not exposed through
`create_empty_env`):

* All arrays zero, `active=False`, `inverse_mass=0`, `inverse_inertia=0`, `friction=1`,
  `restitution=0`, `gravity=[0,-9.81]`, `n_vertices[poly]=4` (constant), `n_vertices[circle]=0`,
  `joint.global_position = 256.0`, `thruster` all zero, `collision_matrix = ~eye(N)`.
* `collision_mode = ones`, with `[:SF] = 2` for polygons (`2` = "collides with everything"); circles
  are all `1`.
* Polygon 0 — **floor**: position `[2.5, -4.8]`, vertices
  `[[2.5,5.2],[2.5,-5.2],[-2.5,-5.2],[-2.5,5.2]]`, `active=True`.
* Polygon 1 — **left wall**: position `[0,0]`, vertices `[[-5,5],[0,5],[0,0],[-5,0]]`, `active=True`.
* Polygon 2 — **right wall**: position `[0,0]`, vertices `[[5,5],[10,5],[10,0],[5,0]]`, `active=True`.
* Polygon 3 — **ceiling**: position `[2.5, 10.2]`, vertices `[[5,5.2],[2.5,-5.2],[-2.5,-5.2],[-2.5,5.2]]`,
  `active=True`.
* Polygons `4..P-1`: all zeros, `active=False`.
* Finally `create_empty_sim` calls `recalculate_mass_and_inertia(state, static, ones(P), ones(C))`.
  Because every `inverse_mass` is `0` at that point, the computed masses/inertias are multiplied by
  `(inverse_mass != 0)` → everything stays `0`, and the polygon centroid shift
  (`pos_diff`) is zeroed. Net effect: **all bodies are immovable in an empty env**; a level
  builder must set `inverse_mass`/`inverse_inertia` (usually via
  `recalculate_mass_and_inertia` with densities) after writing geometry.

(`create_empty_sim` is required to produce `SF >= 4` slots, and `P, C, J, T >= 1` for many of the
`arange` loops; the presets satisfy that.)

### 7.2 `permute_state(rng, env_state, static_env_params)` — shape-order randomisation

Used for permutation-invariance augmentation. It permutes the shape slots *and* fixes up every
index pointing at them:

```python
rng, *_rngs = jax.random.split(rng, 5)
idxs_circles_permuted  = random.permutation(_rngs[0], arange(C), independent=True)
idxs_polygons_permuted = arange(P)
idxs_polygons_permuted[SF:] = random.permutation(_rngs[1], arange(P)[SF:], independent=True)   # SF kept fixed
idxs_joints_permuted   = random.permutation(_rngs[2], arange(J), independent=True)
idxs_thrusters_permuted= random.permutation(_rngs[3], arange(T), independent=True)
combined = concat([idxs_polygons_permuted, idxs_circles_permuted + P])
inverse_permutation = argsort(combined)
```

then `env_state.replace(...)` with, in two passes:

1. polygon/circle per-shape arrays and pytrees permuted by their permutations;
   `joint.a_index/b_index := inverse_permutation[...]`,
   `thruster.object_index := inverse_permutation[...]`.
2. `thruster_bindings`, `motor_bindings`, `motor_auto`, whole `joint` and whole `thruster` pytrees
   permuted by their own permutations.
3. `collision_matrix = calculate_collision_matrix(static_env_params, joint)` recomputed.

Notes: polygons `0..SF-1` (floor/walls/ceiling) never move; permutation is applied *after* the
index remap, so the invariant `joint.a_index ∈ [0,N)` is preserved (a joint's index is a unified
shape index, hence the `+P` offset trick and the `argsort` inverse). Mass/inertia are not recomputed
(they follow the shapes). `independent=True` is the "no fixed points required" flag of
`jax.random.permutation`.

### 7.3 Action conversion helpers

Covered in §5 (`index_motor_actions`, `index_thruster_actions`, `convert_continuous_actions`,
`convert_discrete_actions`, `convert_multi_discrete_actions`).

### 7.4 Other state builders (outside `utils.py`, needed in practice)

* `jax2d.scene`: `add_circle_to_scene`, `add_rectangle_to_scene`, `add_joint_to_scene`,
  `add_thruster_to_scene`, `create_ground`, `zero_all_roles_and_highlighted`,
  `random_polygon`, … — the UED layer (`kinetix/environment/ued/mutators.py`,
  `distributions.py`, `locomotion_distribution.py`) builds levels with these plus
  `recalculate_mass_and_inertia` and `calculate_collision_matrix`. Out of scope for this module but
  the invariants it must maintain are: `motor_bindings ∈ [0,MB)`, `thruster_bindings ∈ [0,TB)`,
  `a_index/b_index/object_index ∈ [0,N)`, `shape_roles ∈ [0,4)`, `n_vertices ≥ 3` for polygons,
  polygons `0..SF-1` immovable and `collision_mode=2`.
* `kinetix/util/saving.py::expand_env_state` and `kinetix/data/expanding_utils.py` (§9).

---

## 8. `wrappers.py`

`GymnaxWrapper`: stores `_env`, proxies all other attribute access via `__getattr__`, so
`wrapper.static_env_params` etc. work. One wrapper:

### `LogWrapper` (+ `LogEnvState`)

```python
@struct.dataclass
class LogEnvState:
    env_state: Any
    episode_returns: float
    episode_lengths: int
    returned_episode_returns: float
    returned_episode_lengths: int
    timestep: int
```

* `reset(key, env_params=None, override_reset_state=None)` → `(obs, LogEnvState(env_state, 0., 0,
  0., 0, 0))`.
* `step(key, state, action, env_params=None, override_reset_state=None)`:
  * if `override_reset_state` is a `LogEnvState`, it is unwrapped to `.env_state`;
  * calls the inner env with `state.env_state`;
  * `new_return = state.episode_returns + reward`, `new_length = state.episode_lengths + 1`;
  * new state =
    ```
    episode_returns          = new_return  * (1 - done)
    episode_lengths          = new_length  * (1 - done)
    returned_episode_returns = state.returned_episode_returns * (1 - done) + new_return * done
    returned_episode_lengths = state.returned_episode_lengths * (1 - done) + new_length * done
    timestep                 = state.timestep + 1
    ```
    (`done` is bool, so `1 - done` is 0/1; lengths are computed in float and only become ints
    again by `int`-casting on use — a faithful port can keep them as f32 and cast at the API).
  * **`info` is augmented with the *previous* state's episode summary**, then overwritten keys:
    ```
    info["returned_episode_returns"] = state.returned_episode_returns        # pre-step value
    info["returned_episode_lengths"] = state.returned_episode_lengths        # pre-step value
    info["returned_episode_solved"]  = info["GoalR"]
    info["timestep"]                 = state.timestep                        # pre-increment
    info["returned_episode"]         = done
    ```
    i.e. the "returned_*" values lag by one step; they are the *completed* episode's totals as of
    the previous step. This is the standard gymnax convention and is relied upon by the loggers.
  * jitted with `static_argnums=(0, 4)`.
* `__hash__` = `hash(self._env)`, `__eq__` compares hashes.

Nothing else in `wrappers.py` — no reward normalisation, no frame stacking, no action repeat
(frame skip lives in the env, §3.3).

---

## 9. Data layer

### 9.1 `kinetix/data/bc_types.py::ActionEnvStateMask`

```python
class ActionEnvStateMask(NamedTuple):
    action:      jnp.ndarray   # (..., MB+TB)      expert action in the *raw* action space
    env_state:   Any           # EnvState (possibly batched: leading batch dim on every leaf)
    mask:        jnp.ndarray   # (...,)     True for valid/successful transitions
    action_mask: jnp.ndarray   # (..., MB+TB) bool, see §5.5
    done:        jnp.ndarray | None = None     # present for trajectory data only
```

### 9.2 Expanding a level to a bigger `StaticEnvParams`

`kinetix/data/expanding_utils.py` provides `expand_env_state_numpy` (single) and
`expand_env_state_numpy_batched`; they are CPU/NumPy re-implementations of
`kinetix/util/saving.py::expand_env_state` (JAX) and are pinned against it by
`test/test_expand_env_state.py`. Algorithm (identical in both, and in the JAX original):

1. Infer source sizes from array shapes:
   `num_rects = len(polygon.position)`, `num_circles = len(circle.position)`,
   `num_joints = len(joint.a_index)`, `num_thrusters = len(thruster.object_index)`
   (batched: axis 1).
2. Raise if `num_rects > P`, `num_circles > C` or `num_joints > J` (note: **thrusters are not
   checked**).
3. Pad *at the end* (zeros of the same dtype) up to the destination size:
   * polygons → `polygon` (whole pytree), `polygon_shape_roles`, `polygon_highlighted`,
     `polygon_densities`;
   * circles → `circle`, `circle_shape_roles`, `circle_highlighted`, `circle_densities`;
   * joints → `joint`, `motor_bindings`, `motor_auto`;
   * thrusters → `thruster`, `thruster_bindings`;
   * `added_rects = P - num_rects`.
4. If `added_rects > 0`, remap unified shape indices:
   `idx = where(idx >= num_rects, idx + added_rects, idx)` for `joint.a_index`, `joint.b_index`,
   `thruster.object_index` (the `+added_rects` shift is applied to the *circle* index range, because
   circles are stored after polygons in the unified index space).
5. Always (unconditionally) replace the manifolds with freshly zeroed ones of the destination shape
   and recompute `collision_matrix = calculate_collision_matrix(dst_static, joint)`.

The NumPy versions additionally: convert everything to `np.ndarray`, replicate the `J*J` joint
propagation loop of `calculate_collision_matrix` literally (`_np_calculate_collision_matrix`), and —
in `_np_calculate_collision_matrix_batched` — vectorise that loop over the batch axis with
advanced indexing (`cm[B, a, :]`, `cm[B[:,None], M[None,:], a[:,None]]`) while keeping the *same*
order of updates (row a, row b, col a, col b, applied only where the joint is active). Order
matters: the algorithm is sequential in `j_idx` within each of the `J` rounds, and later joints
read earlier joints' writes.

### 9.3 `data_utils.py` — zarr/grain loaders

This module is I/O, not env semantics; the parts that constrain an OCaml port are the **shard and
batching contract**.

* Storage layout: a zarr *group* whose array keys are shards. Each record is a structured array with
  fields named `action`, `mask`, `action_mask`, `done` (trajectory shards only), `level_rngs`
  (optional, dropped), and flattened `env_state/...` keys — exactly the leaf paths of `EnvState`,
  e.g. `env_state/polygon/position`, `env_state/acc_rr_manifolds/active`,
  `env_state/motor_bindings`; see `bc_utils.map_raw_dict_to_action_env_state` for the full list
  (it is the authoritative name↔field map).
* `_prepare_shard_list(shard_names, seed, maximum_number_of_shards, n_val_shards)`:
  `random.seed(seed); random.shuffle(names)`; if `maximum_number_of_shards > 0` keep the first
  `maximum_number_of_shards`; then **validation shards are the first `n_val_shards` of that list**
  and training shards are the rest (assert `n_val_shards < len(names)`). Empty shards
  (`shape[0] == 0`) are filtered out *before* seeding. Bit-identical shard order across languages
  requires reimplementing CPython's `random.shuffle` (MT19937 + `_randbelow` Fisher–Yates); the
  names are `sorted(root.array_keys())` before shuffling.
* `_ZarrDataSourceBase`: concatenates shards logically; `cumulative_lengths = cumsum([0] + lens)`;
  `total_batches = total_records // batch_size`; `__getitem__(i)` slices
  `[i*batch_size, (i+1)*batch_size)` and stitches across shard boundaries by recursion
  (`_get_range`).
* `_make_grain_loader`: `grain.ShardOptions(shard_index, shard_count, drop_remainder=True)` +
  `IndexSampler(num_records, shard_options, shuffle=True, seed)` + `DataLoader(worker_count=0)` —
  i.e. each of the `total_shard_count` workers sees a disjoint, deterministically shuffled view
  with the tail dropped.
* `PostBatchWrapper` (a `grain.MapTransform`) applies
  `bc_utils.expand_env_state_numpy_batched(env_state, static_env_params)` when
  `should_expand_static_env_params=True` — so mixed-size datasets are expanded to the training size
  after batching.
* `MultiFileBatchDataSource`: several `ZarrBatchDataSource`s mixed per batch, drawing
  `num_elems_from_each[i] = int(batch_size * proportions[i])` records from source `i`
  (with `sum(...) == batch_size` asserted) and using the index
  `(batch_index * 15485863) % len(source)` to decorrelate sources; results are concatenated along
  axis 0. `len = sum(len(s)) // len(sources)`.
* `ZarrTrajDataSource`: same shard machinery but records are `(T, 1, ...)` and are `squeeze(2)`-ed
  to `(T, ...)`; `mask = ones(action.shape[:2])`; `done` is popped out and re-attached via
  `_replace(done=done)`.
* `ShuffledDatasetManager.load_next_batch()`: replays the epoch; on `StopIteration` it does
  `seed += 1`, rebuilds the loader (and a **new** data source, re-shuffling shards) and retries,
  so iteration is infinite. `TrajectoryDatasetManager` mirrors this but rebuilds
  `ZarrTrajDataSource` with the new seed.
* Validation: `load_validation_batch()` reads at most `val_batch_size` records from the reserved
  val shards in order, concatenating.

---

## 10. Tests as a conformance suite

`test/` contains four runnable checks; a port should reproduce them as golden tests.

1. `test_env_hash.py` (conformance, `env`):
   * `hash(env)` must differ when only `EntityObservations.ignore_mask` differs, and equal for equal
     configs; `KinetixEnv.__eq__` is hash equality.
   * Two envs differing only in `ignore_mask`, each jitted, must return their *own* observation:
     `obs.attention_mask is not None` for `ignore_mask=False` and `is None` for `ignore_mask=True`,
     both from `reset` on the same `create_empty_env(StaticEnvParams())` state. This pins the
     requirement that observation configuration participates in the env's identity/cache key.
2. `test_action_mask.py` (conformance, §5.5): `get_valid_action_mask` (JAX) ==
   `get_valid_action_mask_np` (NumPy) for batches of size 1, 64, 256, 4096 and for several
   `(J, T, MB, TB)` combos; it asserts all-False when no joint/thruster is active and all-False when
   all joints are fixed, and (comparison only, no assertion) exercises the all-active/non-fixed
   case.
3. `test_expand_env_state.py` (conformance, §9.2): `expand_env_state_numpy`/`_batched` must equal
   `expand_env_state` / `vmap(expand_env_state)` leaf-for-leaf for `s→m`, `s→l`, `m→l` and the
   identity, including that `b_index`/`object_index` referencing a circle shift by `added_rects`.
4. `inverse_render_test.py` (renderer round-trip; useful as a symbolic-layout oracle): renders 128
   sampled levels with `make_render_symbolic(..., clip=False)` and
   `make_render_entities(...)`, inverts them with `make_inverse_render_symbolic` /
   `make_inverse_render_entity`, and asserts the reconstructed `EnvState` matches after
   * masking out inactive shapes/joints/thrusters (inactive leaves replaced by `-1`/`False`),
   * zeroing `polygon.radius` and `circle.vertices`/`n_vertices` (fields unused by the obs),
   * normalising `rotation` into `[0,2π)` for joints/thrusters,
   * zeroing `motor_bindings` for inactive/fixed joints, `thruster_bindings` for inactive thrusters,
     and `*_densities` / `*_shape_roles` for inactive shapes,
   and that re-rendering the reconstruction reproduces the original pixel image exactly. This is the
   strongest available check on the exact feature layout/ordering of §6.1–6.4.

`test_parallel_rms_update.py` tests `kinetix.util.learning.parallel_rms_update` — outside this
module's scope.

---

## 11. Implementation checklist / gotchas for the OCaml port

1. `EnvState` is *flat* per level (no batch dim); batching is the caller's `vmap`. Everything in §1
   is per-level.
2. `frame_skip` substeps run unconditionally; `timestep` increments **once** per step; the sparse
   reward is that of the *first* terminal substep; the "no terminal substep" branch is always 0.
3. `done` = any-terminal-substep ∨ NaN-in-state ∨ `timestep >= max_timesteps` (post-increment).
4. Hazard (`-1`) takes priority over goal (`+1`); both are counts reduced at the end; roles are
   multiplied by `active`; only products `2` and `3` matter.
5. `distance` = sum of *centroid* distances over role-product-2 pairs only; the dense term is
   `-(d_t - d_{t-1}) * dense_reward_scale` (0 when `d_{t-1} == -1` or scale == 0), computed
   *before* `d_t` overwrites `last_distance`, and `last_distance` is forced to `-1` when `done`.
6. Auto-reset selects the reset state/obs with the terminal `done`, leaving reward/done/info
   untouched; the reset function is invoked every step.
7. All three action types produce a `(J+T)` f32 vector clamped to `[-1,1]` (motors) / `[0,1]`
   (thrusters), with `motor_auto` forcing `+1`; the gather through `motor_bindings` /
   `thruster_bindings` is the only coupling between the `(MB+TB)` action vector and the `(J+T)`
   physics vector. Multi-discrete's motor index 2 means **−1**.
8. Symbolic observations: exact column order per §6.1, per-block ordering
   polygons→circles→joints→thrusters→gravity, wall/ceiling polygons 1..SF-1 dropped (flat and
   padded only), rows zeroed where inactive, then `clip(-10,10)` then `nan_to_num`. Entity uses the
   full `P` polygons, appends gravity only to shape nodes, never masks features, and sanitises the
   whole state with `nan_to_num` first.
9. `gravity[1]/10` appears in every symbolic observation (and in the pixel `global_info`) — this is
   the only "environment constant" an agent cannot observe otherwise.
10. `observation_space` is only trustworthy for SYMBOLIC_FLAT / SYMBOLIC_ENTITY *and only with the
    default `n_roles/V/MB/TB/SF`*; PIXELS's space is wrong, and PADDED/BLIND raise.
11. Preserve JAX's out-of-bounds semantics for `.at[].set` / fancy indexing in
    `convert_discrete_actions` (drops writes / clamps reads) if you want bit-identical behaviour for
    malformed actions.

## 12. Open questions

* `NumPy vs JAX` float differences: `permute_state` and the reward reductions are f32 sums whose
  order must match JAX's (`.sum()` over a 1-D array is a tree reduction in XLA, not strictly
  sequential). Bit-exact reproduction of `distance` for many pairs may require emulating a similar
  reduction order; for 1–2 pairs it is a single add.
* Whether the port must reproduce the pixel renderer at all (it is a separate rasteriser with
  textures); §6.5 gives the output contract only.
* `num_static_fixated_polys != 4` breaks the hard-coded observation-length formula in §6.2 and the
  `-3` in `SymbolicObservations.observation_space`; assume `SF = 4` unless the port needs otherwise.
