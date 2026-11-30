# Spec 04 — Kinetix level format, level generators, evaluation metrics

> **Provenance.** Derived by reading the reference sources
> ([FLAIROx/Kinetix](https://github.com/FlairOx/Kinetix),
> [MichaelTMatthews/Jax2D](https://github.com/MichaelTMatthews/Jax2D), both
> MIT licensed); code excerpts are the reference's, quoted to pin a semantic.
> Jax2D is the engine Kinetix embeds; the note describes it as it behaves when
> called from Kinetix. This note is the specification this port is written
> against — see `doc/plan.md` §4.

Source of truth: Kinetix 3.0.2 with its embedded Jax2D
(`jax2d==1.0.1`). Every statement below was read from the code; short excerpts are quoted
verbatim. Where the shipped data disagrees with the code that (today) would produce it, the
discrepancy is called out — the *shipped files are the ground truth for reading*, the code is the
ground truth for *writing*.

Files covered:

* format: `kinetix/util/saving.py`, `kinetix/environment/env_state.py`,
  `kinetix/environment/utils.py` (`create_empty_env`, `permute_state`,
  `static_env_params_from_size`), `jax2d/sim_state.py`, `jax2d/engine.py`
  (`create_empty_sim`, `calculate_collision_matrix`, `get_pairwise_interaction_indices`,
  `calc_nrr`, `get_empty_collision_manifolds`), `jax2d/scene.py`, `kinetix/levels/{s,m,l}/*.json`.
* generators: `kinetix/environment/ued/{distributions,locomotion_distribution,mutators,ued,util,ued_state}.py`.
* metrics: `kinetix/util/{eval_utils,learning,learning_utils,train_utils,config,saving}.py`,
  `kinetix/environment/{env,wrappers}.py`, `experiments/{ppo,sfl,plr,offline_bc}.py`,
  `configs/eval/*.yaml`, `configs/train_levels/*.yaml`, `configs/env_size/*.yaml`.

Companion specs: `01-jax2d-physics.md` (step/solver), `02-kinetix-env.md` (env, spaces,
observations, `LogWrapper`, reward). This document cross-references them where a reimplementation
needs their details.

Notation: `P = num_polygons`, `C = num_circles`, `J = num_joints`, `T = num_thrusters`,
`SF = num_static_fixated_polys` (=4), `V = max_polygon_vertices` (=4), `N = P + C`,
`MB = num_motor_bindings` (=4), `TB = num_thruster_bindings` (=2).

---

## 0. Conventions

* **Unified shape index space.** Shapes are addressed by one index `g ∈ [0, N)`:
  `g ∈ [0, P)` is `state.polygon[g]`, `g ∈ [P, P+C)` is `state.circle[g-P]`
  (`jax2d.engine.select_shape`). Joints (`a_index`, `b_index`), thrusters (`object_index`) and the
  collision matrix all live in this unified space. Shapes are *never* referenced by (type, local
  index) pairs in serialised data or in generated state.
* All floating point is IEEE-754 **binary32**; `int` = int32; `bool` = 1 byte. Level JSON contains
  decimal literals that are the shortest repr of binary32 values (e.g. `-9.8100004196167` is
  `float32(-9.81)`); a reader parses to float64 and **must cast to f32**.
* A `flax.struct.dataclass` is a frozen record (OCaml: immutable record); `x.at[i].set(v)` is
  copy-with-update.
* Randomness is JAX's Threefry-2x32 PRNG. Any statement "sample from key `k`" means: "call the JAX
  primitive named below with that key", because bit-identical level sampling requires porting
  those primitives *exactly* (§3.0).
* `frame_skip = 2` in every shipped level and in all `env_size` presets (the dataclass default is
  `1`; the config wiring always sets `2`).

---

## 1. On-disk level format

### 1.1 Location and path resolution

```python
BASE_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "levels"))

def get_correct_path_of_json_level(l: str):
    if not l.endswith(".json"):
        l = l + ".json"
    if os.path.isabs(l) or l.startswith("."):
        return l
    return os.path.join(BASE_DIR, l)
```

`BASE_DIR` = `kinetix/levels`. Level names used in configs are *relative paths without the
`.json` suffix*, e.g. `"s/h0_weak_thrust"`. Names containing `.permuteN` are also accepted by the
evaluation loader (§1.11).

* `load_from_json_file(name) -> (EnvState, StaticEnvParams, EnvParams)` — asserts the file exists,
  parses JSON, calls `import_env_state_from_json`.
* `get_env_state_from_json(name) -> EnvState` — wrapper that drops the params.

### 1.2 Top level

A level file is a single JSON object with exactly three keys:

| key | content |
|---|---|
| `env_state` | `EnvState` payload (§1.6) |
| `env_params` | `EnvParams` (§1.4) |
| `static_env_params` | `StaticEnvParams` (§1.5) |

There is no version field, no magic number, no checksum.

### 1.3 Scalar / array encoding convention

**Every array and every tuple is encoded as a JSON object whose keys are the stringified
indices `"0"…"n-1"`, recursively.** Scalars are plain JSON numbers/bools. This is a consequence of
`flax.serialization.to_state_dict`, which registers `list`/`tuple` as
`{str(i): to_state_dict(x) for i, x in enumerate(xs)}` (`flax/serialization.py`,
`_list_state_dict`), i.e. the exporter first `.tolist()`s arrays and then state-dict-ifies.

So a rigid body looks like

```json
{"position": {"0": 2.5, "1": -4.800000190734863},
 "rotation": 0.0,
 "velocity": {"0": 0.0, "1": 0.0},
 ...}
```

and a 2-D array like `vertices` is a two-level object:

```json
"vertices": {"0": {"0": 2.5, "1": 5.19...}, "1": {...}, "2": {...}, "3": {...}}
```

The reader (`normalise`, §1.8) converts any object containing key `"0"` into an array by taking
`v[str(i)]` for `i` in `range(len(v))` — recursively — with one exception: the field name
`screen_dim` is left alone (`StaticEnvParams.screen_dim` must be a tuple; it is overwritten with
the default anyway). Pure JSON arrays are *not* part of the current on-disk format, but a robust
OCaml reader should also accept `[...]`.

### 1.4 `env_params`

`EnvParams(SimParams)` — `kinetix/environment/env_state.py`. Fields, in dataclass order, with the
value found in **every** shipped level file (identical for all 74 levels):

| field | value | note |
|---|---|---|
| `dt` | `0.016666666666666666` (=1/60) | |
| `slop` | `0.01` | |
| `baumgarte_coefficient_joints_v` | `2.0` | |
| `baumgarte_coefficient_joints_p` | `0.7` | |
| `baumgarte_coefficient_fjoint_av` | `2.0` | |
| `baumgarte_coefficient_rjoint_limit_av` | `5.0` | |
| `baumgarte_coefficient_collision` | `0.2` | |
| `joint_stiffness` | `0.6` | |
| `clip_position` | `15` | int |
| `clip_velocity` | `100` | int |
| `clip_angular_velocity` | `50` | int |
| `base_motor_speed` | `6.0` | |
| `base_motor_power` | `900.0` | |
| `base_thruster_power` | `10.0` | |
| `motor_decay_coefficient` | `0.1` | |
| `motor_joint_limit` | `0.1` | |
| `base_friction` | `0.4` | |
| `max_timesteps` | `256` | int |
| `pixels_per_unit` | `100` | int |
| `dense_reward_scale` | `0.1` | **but runtime uses 0.2** — see below |
| `num_shape_roles` | `4` | |

These are exactly the dataclass defaults, so files carry no level-specific physics.

**The file's `env_params` is not used at runtime.** `load_evaluation_levels` discards it, and the
training/eval env is built from the hydra config (`env.dense_reward_scale`, which is `0.2` in
`configs/env/{symbolic,entity,...}.yaml`, and `frame_skip=2`), via
`generate_params_from_config` (`kinetix/util/config.py`):

```python
env_params = EnvParams().replace(dense_reward_scale=config["dense_reward_scale"])
```

So a hand-designed level is *evaluated* with `dense_reward_scale = 0.2` unless the config says
otherwise. (Only `env_size_type: custom` loads `env_params` from a file — see §2.3.)

### 1.5 `static_env_params`

`StaticEnvParams(StaticSimParams)`. Identical for all levels of a set except the four capacity
counts:

| field | s | m | l | all others |
|---|---|---|---|---|
| `num_polygons` | 5 | 6 | 12 | |
| `num_circles` | 2 | 3 | 4 | |
| `num_joints` | 1 | 2 | 6 | |
| `num_thrusters` | 1 | 2 | 2 | |
| `max_polygon_vertices` | 4 | 4 | 4 | |
| `num_solver_iterations` | 10 | 10 | 10 | |
| `solver_batch_size` | 16 | 16 | 16 | |
| `do_warm_starting` | true | true | true | |
| `num_static_fixated_polys` | 4 | 4 | 4 | |
| `screen_dim` | (500,500) | (500,500) | (500,500) | encoded as `{"0":500,"1":500}` |
| `downscale` | 4 | 4 | 4 | |
| `frame_skip` | 2 | 2 | 2 | |
| `max_shape_size` | 2 | 2 | 2 | |
| `num_motor_bindings` | 4 | 4 | 4 | |
| `num_thruster_bindings` | 2 | 2 | 2 | |

Two of these are **ignored on load**: `normalise` skips `screen_dim`, and the importer does

```python
norm_static["downscale"] = static_env_params_target.downscale
...
new_static_env_params = new_static_env_params.replace(screen_dim=static_env_params_target.screen_dim)
```

so `screen_dim` is always `(500,500)` and `downscale` always `4` after loading (both defaults). All
other fields *are* taken from the file, including `frame_skip` — but the runtime env is
constructed with the config's `static_env_params`, not the loaded one, except for its shape
capacities (§1.11).

### 1.6 `env_state` payload

`env_state` is a flat object with these keys (order irrelevant):

```
polygon, circle, joint, thruster, collision_matrix,
acc_rr_manifolds, acc_cr_manifolds, acc_cc_manifolds, gravity
```

Note what is **absent**: `thruster_bindings`, `motor_bindings`, `motor_auto`,
`polygon_shape_roles`, `circle_shape_roles`, `polygon_highlighted`, `circle_highlighted`,
`polygon_densities`, `circle_densities`, `timestep`, `last_distance`. Those live in `EnvState` but
are serialised *inside* the per-object records instead (role/density/highlighted) or not at all
(bindings are per-joint/per-thruster fields; `motor_auto`, `timestep`, `last_distance` are never
written and therefore always take their `create_empty_env` values after a load: all-`False`,
`0`, `-1.0`). **Consequence: a level can never have auto-motors, and its stored `timestep` /
`last_distance` are not persisted.**

#### 1.6.1 `polygon` / `circle` — arrays of `P` / `C` rigid-body objects

Each element is `RigidBody`'s 13 fields plus three injected fields:

| field | type | injected? |
|---|---|---|
| `position` | f32[2] | |
| `rotation` | f32 | |
| `velocity` | f32[2] | |
| `angular_velocity` | f32 | |
| `inverse_mass` | f32 | 0 ⇒ fixated (immovable) |
| `inverse_inertia` | f32 | 0 ⇒ angle-locked |
| `friction` | f32 | |
| `restitution` | f32 | `0.0` in all shipped levels |
| `collision_mode` | int | see below |
| `active` | bool | slot occupancy flag |
| `n_vertices` | int | polygon only (circles carry junk, see gotcha) |
| `vertices` | f32[V][2] | polygon only; local space, **clockwise from the top-left vertex**, centroid-relative |
| `radius` | f32 | circle only (polygons carry junk) |
| `role` | int | injected by exporter |
| `density` | f32 | injected by exporter |
| `highlighted` | bool | injected by exporter, **discarded on load** |

`collision_mode` semantics (`jax2d/collision.py`):

```python
def should_collide(a, b):
    return ((a.collision_mode == 2) | (b.collision_mode == 2)) | (a.collision_mode * b.collision_mode > 0)
```

i.e. 1 = normal, 0 = "ghost for ghosts" (two 0s do not collide), 2 = collides with everything. The
`create_empty_sim` template sets mode `2` for the `SF` fixture polygons and `1` elsewhere. Shipped
data contains 0, 1 and 2 (mode 0 appears 76 times among the 674 polygon slots).

**Roles** (`num_shape_roles = 4`) — used by the reward function only:

| role | meaning | colour |
|---|---|---|
| 0 | neutral / scenery (floor, walls, obstacles) | grey `[160,160,160]` |
| 1 | the agent / "ball" | green `[0,204,0]` |
| 2 | the goal | blue `[0,102,204]` |
| 3 | lava / death | red `[255,102,102]` |

(`kinetix/render/renderer_pixels.py::ROLE_COLOURS`.) Invariants observed in procedural generation
(§3.2, §3.3.5): at most one role-1 and at most one role-2 shape; roles 1 and 2 are never jointed to each
other; role-3 shapes are never jointed to anything.

**Junk fields.** Procedural generation writes whole `RigidBody` records into slots of either array,
so unused fields are *not* zeroed. Observed in shipped files: 53 circle slots with
`n_vertices = 4`, 63 polygon slots with `radius ∈ {0.1, 0.2}`, circles with `collision_mode = 2`.
A faithful reader/writer must round-trip these verbatim and **must not interpret** `n_vertices` on
a circle or `radius` on a polygon. All *active* polygons in the shipped sets have `n_vertices = 4`.

#### 1.6.2 `joint` — array of `J` objects

`Joint`'s 16 fields plus `motor_binding`:

| field | type | meaning |
|---|---|---|
| `a_index` | int | unified index of body A |
| `b_index` | int | unified index of body B |
| `a_relative_pos` | f32[2] | anchor in A's local frame |
| `b_relative_pos` | f32[2] | anchor in B's local frame |
| `global_position` | f32[2] | **cached**, world position; recomputed by the solver each step |
| `active` | bool | |
| `acc_impulse` | f32[2] | warm-start cache |
| `acc_r_impulse` | f32 | warm-start cache |
| `motor_speed` | f32 | rad/s multiplier |
| `motor_power` | f32 | max torque multiplier |
| `motor_on` | bool | motion allowed (multi/continuous actions feed it) |
| `motor_has_joint_limits` | bool | |
| `min_rotation` | f32 | rad |
| `max_rotation` | f32 | rad |
| `is_fixed_joint` | bool | fixed (weld) rather than revolute |
| `rotation` | f32 | fixed joint's relative angle |
| `motor_binding` | int | **injected**: which of the `MB` motor action groups drives this joint |

`motor_binding ∈ [0, MB)`. All malformed/`active=false` slots are still present and carry
`motor_binding` (`0` by default). Generated levels keep `a_index < b_index` (see §3.3.2), but the
reader must not assume it.

#### 1.6.3 `thruster` — array of `T` objects

`Thruster`'s 6 fields plus `thruster_binding`:

| field | type | meaning |
|---|---|---|
| `object_index` | int | unified index of the attached body |
| `relative_position` | f32[2] | attachment point in the body frame |
| `rotation` | f32 | thrust direction |
| `power` | f32 | force magnitude multiplier |
| `global_position` | f32[2] | cached |
| `active` | bool | |
| `thruster_binding` | int | **injected**: `[0, TB)` action group |

#### 1.6.4 `collision_matrix`

`bool[N][N]`, encoded as a two-level index object. Definition
(`jax2d/engine.py::calculate_collision_matrix`):

```python
collision_matrix = jnp.logical_not(jnp.eye(matrix_size, dtype=bool))     # matrix_size = P + C
# then, for each joint j (scanned num_joints times over arange(num_joints)):
row = collision_matrix[j.a_index] & collision_matrix[j.b_index]
col = collision_matrix[:, j.b_index] & collision_matrix[:, j.a_index]
joint_collisions = row & col
new[j.a_index, :] = new[:, j.a_index] = new[j.b_index, :] = new[:, j.b_index] = joint_collisions
new = where(j.active, new, old)
```

Starting from "everything collides except with itself", each active joint *removes* collisions
between the four "groups" `{(a,a), (a,b), (b,a), (b,b)}` in the way that makes two jointed bodies
and everything jointed to them mutually non-colliding. The matrix is symmetric with `False` on the
diagonal.

**The stored matrix is ignored.** `import_env_state_from_json` restores it and then immediately
overwrites it:

```python
env_state_target = env_state_target.replace(
    collision_matrix=calculate_collision_matrix(new_static_env_params, env_state_target.joint)
)
```

So the matrix is a *derived* value: always recompute from `joint`. (A reader may parse and discard
it; a writer must emit `calculate_collision_matrix(static, state.joint)`.)

#### 1.6.5 `acc_rr_manifolds` / `acc_cr_manifolds` / `acc_cc_manifolds`

Warm-start caches of `CollisionManifold` = `{normal: f32[2], penetration: f32,
collision_point: f32[2], active: bool, acc_impulse_normal: f32, acc_impulse_tangent: f32,
restitution_velocity_target: f32}`. Sizes (`get_pairwise_interaction_indices`, `calc_nrr`):

* `ncc = C*(C-1)/2`, stored as a **flat list of `ncc`** objects.
* `ncr = P*C`, flat list of `ncr` objects (CR pairs are `(circle i, polygon j)` in
  `for c in 0..C-1: for r in 0..P-1` order).
* `nrr = P*(P-1)/2 - SF*(SF-1)/2`, stored as a **flat list of `2*nrr`** objects (each rr pair
  contributes two entries: `[i,0]` then `[i,1]`, i.e. one per body of the pair).

Example `s` (P=5, C=2, SF=4): `ncc=1`, `ncr=10`, `nrr=4` ⇒ 1 + 10 + 8 = 19 entries.
Every leaf of all three arrays is `0`/`false` in **all 74 shipped files** (verified), and the
importer's rr path is buggy anyway (§1.8). Treat as zeros.

#### 1.6.6 `gravity`

`f32[2]`, `{"0": 0.0, "1": -9.8100004196167}` in every shipped level. This *is* used (it is not
overwritten by the loader), and is the only per-level physical quantity that varies in generated
levels (§3.3.9).

### 1.7 Capacity and the padding convention

**Files are exactly capacity-sized.** For every shipped level, `len(env_state["polygon"]) ==
static_env_params["num_polygons"]` and likewise for `circle`, `joint`, `thruster`
(verified for all 74 files):

| set | polygons | circles | joints | thrusters |
|---|---|---|---|---|
| `s/` | 5 | 2 | 1 | 1 |
| `m/` | 6 | 3 | 2 | 2 |
| `l/` | 12 | 4 | 6 | 2 |

Unused slots are **trailing, inactive** records (`active: false`) with otherwise arbitrary/zero
contents; they are not stripped. Active counts per level vary (e.g. `l/h10_morph_direction_2` uses
5 of 12 polygons), so "padding" means *inactive suffix*, not a compact prefix.

Two consequences for a reimplementation:

1. Reading never needs to guess sizes: the file's own `static_env_params` gives the capacity, and
   all four arrays must match it.
2. Growing a level (e.g. evaluating an `s` level with `l`-sized buffers) is done by
   `expand_env_state`, which **appends** dummies at the end and shifts unified indices
   (§1.10). The padding convention is therefore "holes anywhere, appended dummies at the end of
   the polygon array".

The static scene occupies the first `SF = 4` polygon slots, always active
(`jax2d/engine.py::create_empty_sim` with `scene_size=5`, `floor_offset=0.2`), all with
`inverse_mass = inverse_inertia = 0`, `collision_mode = 2`, `n_vertices = 4`, `friction = 1`,
`restitution = 0`:

| slot | `position` | `vertices` (local, in order) |
|---|---|---|
| 0 floor | (2.5, −4.8) | (2.5, 5.2), (2.5, −5.2), (−2.5, −5.2), (−2.5, 5.2) |
| 1 left wall | (0, 0) | (−5, 5), (0, 5), (0, 0), (−5, 0) |
| 2 right wall | (0, 0) | (5, 5), (10, 5), (10, 0), (5, 0) |
| 3 ceiling | (2.5, 10.2) | (5, 5.2), (2.5, −5.2), (−2.5, −5.2), (−2.5, 5.2) |

`create_empty_env` (`kinetix/environment/utils.py`) additionally zero-fills/one-fills the EnvState
extras: `thruster_bindings = 0`, `motor_bindings = 0`, `motor_auto = false`,
`*_shape_roles = 0`, `*_highlighted = false`, `*_densities = 1.0`, `timestep = 0`,
`last_distance = -1.0`. These are the defaults every loader path starts from.

### 1.8 Reading a level — `import_env_state_from_json`

Faithful pseudocode (as implemented; quirks flagged):

```
import_env_state_from_json(J):
  normalise(k, v):
      if k == "screen_dim": return v
      if v is object and "0" in v:
          return jnp.array([normalise(k, v[str(i)]) for i in range(len(v))])
      return v

  params  = restore(EnvParams,         {k: normalise(k,v) for k,v in J["env_params"].items()})
  nstatic = {k: normalise(k,v) for k,v in J["static_env_params"].items()}
  nstatic["downscale"] = 4                       # forced default
  static  = restore(StaticEnvParams, nstatic)
  static  = static with screen_dim = (500,500)   # forced default

  T = create_empty_env(static)                   # static scene at slots 0..3 + zeros elsewhere

  for i in 0..C-1: T = load_body(T, i, is_poly=false)
  for i in 0..P-1: T = load_body(T, i, is_poly=true)
  for i in 0..J-1:
      src = J["env_state"]["joint"][i]  (copy)
      binding = src.pop("motor_binding")
      obj = restore(Joint, {k: normalise(k,v) for k,v in src.items()})
      T.joint[i] = cast(obj, dtypes(T.joint))      # astype to target dtypes
      T.motor_bindings[i] = binding
  for i in 0..T-1:
      src = J["env_state"]["thruster"][i]  (copy)
      binding = src.pop("thruster_binding")
      obj = restore(Thruster, {...})
      T.thruster[i] = cast(...); T.thruster_bindings[i] = binding

  load_manifolds(T, J["env_state"])               # buggy, see below
  T.collision_matrix = calculate_collision_matrix(static, T.joint)   # stored matrix discarded
  return (T, static, params with max_timesteps = 256)

load_body(T, i, is_poly):
  src   = copy(J["env_state"]["circle"|"polygon"][i])
  role  = src.pop("role"); density = src.pop("density")
  if "highlighted" in src: src.pop("highlighted")            # value dropped
  obj   = restore(RigidBody, {k: normalise(k,v) for k,v in src.items()})
  T.<body>[i]      = cast(obj, dtypes(T.<body>))             # every field astype'd
  T.<body>_roles[i]    = role
  T.<body>_densities[i] = density
```

Quirks that a port must decide about explicitly:

1. `restore` = `flax.serialization.from_state_dict`, which for struct dataclasses requires **the
   exact field set**: a missing field raises `Missing field …`, an extra field raises
   `Unknown field(s) …`. So every body object must contain all 13 `RigidBody` fields, every joint
   all 16 `Joint` fields (+`motor_binding`), every thruster all 6 (+`thruster_binding`), and
   `env_params`/`static_env_params` must contain exactly their dataclass fields.
2. `highlighted` is parsed then thrown away ⇒ `polygon_highlighted`/`circle_highlighted` are always
   all-`False` after a load.
3. Only `max_timesteps` of the returned `EnvParams` is forced to the default:
   `new_env_params.replace(max_timesteps=env_params_target.max_timesteps)` with
   `env_params_target = EnvParams()` ⇒ 256. (All other `env_params` fields survive — but the
   caller discards them anyway.)
4. The rr-manifold restore loop `for i in range(nrr)` reads JSON entries `i` and `i+1` but only
   assigns slot `i` (the second `.replace(...)` result is discarded). Since the input is all zeros
   this is harmless; a port should simply zero all manifolds.
5. Dtypes are not taken from the file but from `create_empty_env(static)` per field
   (`astype(new, all)`), i.e. f32/int32/bool as tabulated in §1.6.
6. Nothing validates geometry (a level may have `inverse_mass` inconsistent with
   `density × area`). `load_world_state_pickle` performs that check
   (`check_if_mass_and_inertia_are_correct`) but the JSON path does not.

### 1.9 Writing a level — `export_env_state_to_json`

```
export_env_state_to_json(filename, env_state, static_env_params, env_params):
  out = {polygon: [], circle: [], joint: [], thruster: [],
         collision_matrix: state_dict(env_state.collision_matrix.tolist()),
         acc_rr_manifolds: [], acc_cr_manifolds: [], acc_cc_manifolds: [],
         gravity: state_dict(env_state.gravity.tolist())}
  for i in 0..C-1: out.circle.append( body_json(env_state.circle, env_state.circle_shape_roles,
                                                env_state.circle_densities, env_state.circle_highlighted, i) )
  for i in 0..P-1: out.polygon.append( body_json(polygon…, i) )       # note: circles first, then polygons
  for i in 0..J-1: out.joint.append( {**state_dict(joint[i]), "motor_binding": motor_bindings[i]} )
  for i in 0..T-1: out.thruster.append( {**state_dict(thruster[i]), "thruster_binding": thruster_bindings[i]} )
  ncc,ncr,nrr,_,_,_ = get_pairwise_interaction_indices(static_env_params)
  for i in 0..nrr-1: out.acc_rr_manifolds += [ state_dict(acc_rr[i,0]), state_dict(acc_rr[i,1]) ]
  for i in 0..ncr-1: out.acc_cr_manifolds += [ state_dict(acc_cr[i]) ]
  for i in 0..ncc-1: out.acc_cc_manifolds += [ state_dict(acc_cc[i]) ]
  write JSON {env_state: out,
              env_params: state_dict(env_params),
              static_env_params: state_dict(static_env_params)}
```

* Output length is `static_env_params`'s capacity, so writer and reader agree on padding.
* `motor_auto`, `timestep`, `last_distance` are not written (never persisted).
* Key order in the emitted JSON is `polygon, circle, joint, thruster, collision_matrix,
  acc_*, gravity` inside `env_state`; irrelevant for a reader.
* The exporter is in `kinetix/util/saving.py` and is what the GUI editor calls
  (`kinetix/editor.py`); it is not used by the training scripts.

### 1.10 `expand_env_state` — reload a level into larger buffers

`kinetix/util/saving.py::expand_env_state(env_state, static_env_params, ignore_collision_matrix=False)`.
This is how mixed-size evaluation sets are made homogeneous, and how `train_level_mode: random_all`
re-expands levels (§3.7).

```
num_rects, num_circles, num_joints, num_thrusters = current array lengths
if any current count > capacity: raise
if num_rects   < P: added_rects   = P - num_rects;   append added_rects zero records to
                     polygon, polygon_shape_roles, polygon_highlighted, polygon_densities
if num_circles < C: append (C - num_circles) zeros to circle, circle_shape_roles,
                     circle_highlighted, circle_densities
if num_joints  < J: append zeros to joint, motor_bindings, motor_auto
if num_thrusters < T: append zeros to thruster, thruster_bindings

# renumber unified indices: appended polygons sit at the END, i.e. after the existing polygons but
# BEFORE the circles, so every index that used to point at a circle must shift by added_rects.
_modify_index(idx) = idx if idx < num_rects else idx + added_rects
if added_rects > 0:
    joint.a_index, joint.b_index, thruster.object_index = _modify_index(…)

collision_matrix = calculate_collision_matrix(static_env_params, joint)   # unless ignore_collision_matrix
acc_*_manifolds  = get_empty_collision_manifolds(static_env_params)
```

Notes: dummies are `jnp.zeros` in every field, hence `active=false`, `role=0`, `density=0.0`,
`motor_binding=0`, `thruster_binding=0`. Masses/inertia are **not** recomputed (dummies stay
`inverse_mass=0`). The function never shrinks (passing smaller buffers raises).

### 1.11 `load_evaluation_levels`

```
load_evaluation_levels(names, static_env_params_override=None):
  should_permute[i] = ".permute" in names[i];  names = re.sub(r"\.permute\d+", "", names)
  for each name: (state_i, static_i, _) = load_from_json_file(name)
  biggest = static_env_params_override or elementwise-max(static_0 … static_{k-1})
  states  = [expand_env_state(s, biggest) for s in states]
  rngs    = split(PRNGKey(0), len(states))
  states  = [permute_state(rng, s, biggest) if should_permute else s]
  return (stack(states), biggest)                       # leading axis = level index
```

Details worth pinning down:

* The elementwise max is `jax.tree.map(lambda *x: max(x), *all_static_env_params)` over *leaves*;
  `screen_dim` and `frame_skip` etc. are maxed too.
* `permute_state` is called with the **per-level** static params (`zip(should_permute, all_levels,
  _rngs)` ignores `biggest`) — harmless because permutation counts only use capacities that are
  ≥ the level's own.
* `stack_list_of_pytrees` builds a pytree whose leaves are the concatenated arrays with leading
  level axis.
* Everything (including the `.permute` RNG seed) is deterministic.

### 1.12 `permute_state` — entity-order canonicalisation

`kinetix/environment/utils.py::permute_state(rng, env_state, static)`:

```
rng, _r0, _r1, _r2, _r3 = split(rng, 5)
perm_c  = jax.random.permutation(_r0, arange(C))                      # all circles
perm_p  = [0..SF-1] ++ jax.random.permutation(_r1, arange(SF, P))      # keep fixtures in place
perm_j  = jax.random.permutation(_r2, arange(J))
perm_t  = jax.random.permutation(_r3, arange(T))
combined = concat(perm_p, perm_c + P)                                 # new unified order
inv      = argsort(combined)                                          # old index -> new index
state.polygon, *_roles/_densities/_highlighted = take(perm_p)
state.circle,  *_roles/_densities/_highlighted = take(perm_c)
state.joint.a_index, b_index = inv[a_index], inv[b_index]
state.thruster.object_index  = inv[object_index]
# then permute joints and thrusters (with their bindings):
motor_bindings = motor_bindings[perm_j]; motor_auto = motor_auto[perm_j];
joint = joint[perm_j]; thruster = thruster[perm_t]; thruster_bindings = …[perm_t]
collision_matrix = calculate_collision_matrix(static, joint)
```

This is a pure re-indexing: duplicate-equivalent level, different array order. Used to remove
ordering bias in generated levels (`sample_kinetix_level` always ends with it; the locomotion
generator only with `do_permute_state=True`) and for `*.permuteN` eval levels.

---

## 2. The level sets

### 2.1 Exact directory contents

`kinetix/levels/s/` — 10 levels (capacity 5/2/1/1):

```
h0_weak_thrust              h1_thrust_over_ball        h2_one_wheel_car
h3_point_the_thruster       h4_thrust_aim              h5_rotate_fall
h6_unicycle_right           h7_unicycle_left           h8_unicycle_balance
h9_explode_then_thrust_over
```

`kinetix/levels/m/` — 24 levels (capacity 6/3/2/2):

```
h0_unicycle   h1_car_left   h2_car_right   h3_car_thrust   h4_thrust_the_needle
h5_angry_birds  h6_thrust_over  h7_car_flip  h8_weird_vehicle  h9_spin_the_right_way
h10_thrust_right_easy  h11_thrust_left_easy  h12_thrustfall_left  h13_thrustfall_right
h14_thrustblock  h15_thrustshoot  h16_thrustcontrol_right  h17_thrustcontrol_left
h18_thrust_right_very_easy  h19_thrust_left_very_easy
arm_left  arm_right  arm_up  arm_hard
```

`kinetix/levels/l/` — 40 levels (capacity 12/4/6/2):

```
h0_angrybirds  h1_car_left  h2_car_ramp  h3_car_right  h4_cartpole  h5_flappy_bird
h6_lorry  h7_maze_1  h8_maze_2  h9_morph_direction  h10_morph_direction_2
h11_obstacle_avoidance  h12_platformer_1  h13_platformer_2  h14_simple_thruster
h15_swing_up  h16_thruster_goal  h17_unicycle
hard_beam_balance  hard_cartpole_thrust  hard_cartpole_wheels  hard_lunar_lander  hard_pinball
grasp_hard  grasp_easy
mjc_half_cheetah  mjc_half_cheetah_easy  mjc_hopper  mjc_hopper_easy  mjc_swimmer
mjc_walker  mjc_walker_easy
car_launch  car_swing_around  chain_lander  chain_thrust  gears  lever_puzzle  pr  rail
```

There is **no** `kinetix/levels/locomotion/` directory: the locomotion "set" is procedural (§3.8).

### 2.2 What makes `s` / `m` / `l` different

1. **Capacity** (hence `Environment` buffer shapes, model input size and compute cost):
   5/2/1/1 vs 6/3/2/2 vs 12/4/6/2 for P/C/J/T.
2. **Level count / difficulty tier**: 10 easy, 24 medium, 40 hard; the `l` set also contains the
   MuJoCo ports (`mjc_*`), the `hard_*` puzzles, `grasp_*`, and the part-count-heavy mechanical
   levels (`gears`, `lever_puzzle`, `pr`, `rail`, `chain_*`, `car_*`).
3. **Nothing else.** `env_params` are byte-identical across all three sets, and
   `static_env_params` differ only in the four capacities (§1.4, §1.5). The full physical parameter
   table (dt, solver coefficients, motor/thruster power, clip limits, `max_timesteps=256`,
   `frame_skip=2`, `SF=4`, `V=4`, `MB=4`, `TB=2`, `screen_dim=(500,500)`, `downscale=4`,
   `max_shape_size=2`) is the same.

Structural facts about the shipped data (all 74 levels): gravity `(0, −9.81)`; every active polygon
is a 4-vertex rectangle; `restitution = 0` everywhere; `friction = 1` on every body except where
edited; the four fixture slots are always present and fixated.

### 2.3 Exact per-set config values

`configs/env_size/*.yaml` (merged into the flat hydra config by `normalise_config`, and consumed by
`generate_params_from_config`):

| preset | num_polygons | num_circles | num_joints | num_thrusters | num_motor_bindings | num_thruster_bindings | frame_skip | downscale |
|---|---|---|---|---|---|---|---|---|
| `s` | 5 | 2 | 1 | 1 | 4 | 2 | 2 | 4 |
| `m` | 6 | 3 | 2 | 2 | 4 | 2 | 2 | 4 |
| `l` | 12 | 4 | 6 | 2 | 4 | 2 | 2 | 4 |
| `locomotion` | 10 | 2 | 6 | 1 | 4 | 2 | 2 | 4 |
| `custom` | from `custom_path` JSON | | | | | | | |

`s`/`m`/`l` preset files just say `env_size_name: <size>` + `env_size_type: predefined`; the numbers
come from `static_env_params_from_size` in `kinetix/environment/utils.py`, which matches the JSON
files exactly. `locomotion.yaml` lists the counts explicitly with
`env_size_type: predefined, env_size_name: locomotion`; `custom.yaml` has
`custom_path: l/grasp_easy.json, env_size_type: custom` and then
`load_from_json_file(custom_path)` supplies **either** the level **or** all params
(`env_size_type: custom` is the only path that takes `env_params`/`static_env_params` from a file,
and it still forces `frame_skip` from the config).

`configs/env/*.yaml` relevant to evaluation:

| key | value |
|---|---|
| `action_type` | `multi_discrete` |
| `observation_type` | `symbolic_flat` / `entity` / `symbolic_flat_padded` / `pixels` |
| `dense_reward_scale` | `0.2` (all env presets) |
| `dummy_env` | `False` |

### 2.4 Train/eval level lists

`configs/train_levels/`:

| file | content |
|---|---|
| `s.yaml`, `m.yaml`, `l.yaml` | `train_level_mode: list` + all 10 / 24 / 40 names of that set |
| `train_all.yaml` | all 74 names (`s` ++ `m` ++ `l`, in that order) |
| `mujoco.yaml` | the 7 `l/mjc_*` names |
| `locomotion.yaml` | `train_level_mode: locomotion` |
| `random.yaml` | `train_level_mode: random` |
| `random_all.yaml` | `train_level_mode: random_all` |
| `dummy.yaml` | `train_level_mode: dummy` |

`configs/eval/`:

| file | `eval_levels` | `eval_num_attempts` | `eval_freq` | `EVAL_ON_SAMPLED` |
|---|---|---|---|---|
| `s.yaml` | the 10 `s/…` names, in the order h0,h7,h3,h4,h1,h5,h9,h6,h8,h2 | 20 | 50 | true |
| `m.yaml` | the 24 `m/…` names (h0…h19, then arm_left/right/up/hard) | 20 | 50 | true |
| `l.yaml` | the 40 `l/…` names (h0…h17, hard_*, grasp_hard/easy, mjc_*, car_*, chain_*, gears, lever_puzzle, pr, rail) | 20 | 50 | true |
| `eval_all.yaml` | the 74-name concatenation `s…`, `m…`, `l…` | 20 | 10 | false |
| `mujoco.yaml` | 7 `l/mjc_*` names | 20 | 10 | false |
| `eval_auto.yaml` | `"auto"` (string) | 20 | 10 | false |
| `eval_general.yaml` | `["easy.simple_thruster"]` (stale; no such file ⇒ load fails) | 20 | 10 | false |

`eval_levels: auto` is resolved in `normalise_config`:

```python
if config["eval_levels"] == ["auto"] or config["eval_levels"] == "auto":
    config["eval_levels"] = config["train_levels_list"]
config["num_eval_levels"] = len(config["eval_levels"])
```

and for SFL runs at size `m`/`l`, `eval_num_attempts` is silently forced to `6` ("to avoid a very
weird XLA bug").

### 2.5 The locomotion set (procedural only)

There are no locomotion JSON levels. The set is defined by `configs/env_size/locomotion.yaml`
(P=10, C=2, J=6, T=1) plus `configs/train_levels/locomotion.yaml`
(`train_level_mode: locomotion`), and levels are produced by
`sample_locomotion_level` (`kinetix/environment/ued/locomotion_distribution.py`) with
`ued_params = DEFAULT_UED_PARAMS`, i.e.

```python
DEFAULT_UED_PARAMS = UEDParams(floor_prob_normal=0.75, floor_prob_green=0.0,
                               floor_prob_blue=0.0, floor_prob_red=0.25)
```

Every locomotion level therefore contains: the 4 static fixtures, a rectangular **green (role 1)
torso**, two legs (green, jointed to the torso, motors bound to 0 and 1), two ankles (jointed to the
legs, motors 2 and 3), 0–`max_num_legs` extra legs (each a leg attached under a randomly chosen
parent, motor binding random in `[0, MB)`), a fixated **blue (role 2) goal circle** of radius `0.3`
at `y = 1`, and a floor role drawn from `{0: 0.75, 3: 0.25}`. Full algorithm in §3.8.

### 2.6 Evaluation level grouping

`kinetix/util/config.py::get_eval_level_groups(eval_levels)` builds index groups used to log
aggregate metrics per size and per level family:

```python
group_one = s.split("/")[0]                        # "s" | "m" | "l"
group_two = s.split("/")[1].split("_")[0]           # first token of the filename
group_two = "".join(c for c in group_two if not c.isdigit())
if group_two == "h": group_two = "handmade"
if group_two == "r": group_two = "random"
groups = (f"{group_one}_all", f"{group_one}_{group_two}")
```

So `l/hard_pinball` ⇒ `{l_all, l_hard}`, `m/h14_thrustblock` ⇒ `{m_all, m_handmade}`,
`l/mjc_hopper_easy` ⇒ `{l_all, l_mjc}`, `l/rail` ⇒ `{l_all, l_rail}`. Groups are index vectors into
the eval-result arrays.

---

## 3. Procedural level generators

Sources: `kinetix/environment/ued/util.py` (primitives), `mutators.py` (mutations),
`distributions.py` (random-level distribution + filtering), `locomotion_distribution.py`
(locomotion distribution), `ued.py` (reset-function factory), `ued_state.py` (`UEDParams`),
plus `jax2d/scene.py` (the scene-building helpers the locomotion generator uses).

### 3.0 The random primitives that must be ported exactly

Bit-identical sampling requires the *same* bit-level primitives. The following is the exact
semantics of the JAX calls used (verified against the installed `jax/_src/random.py`,
`_src/prng.py`):

| call | semantics |
|---|---|
| `PRNGKey(seed)` | threefry2x32 key = `(seed as u32, 0)` |
| `split(k, n)` | `threefry_2x32(k, arange(2n).reshape(n,2))` — key `i` of the result is `threefry(k, (2i, 2i+1))`; the keys are returned in a new leading axis, i.e. `split(k,2) = (threefry(k,(0,1)), threefry(k,(2,3)))` |
| `uniform(k, shape, minval, maxval)` | `x = (bits >> 9 \| 0x3F800000).bitcast<f32> - 1.0` (23 random mantissa bits in `[0,1)`), then `max(minval, x*(maxval-minval)+minval)` |
| `randint(k, shape, lo, hi)` | `k1,k2 = split(k)`; draw two `nbits`-wide blocks, `span = max(hi-lo, 1)`, combine as double-width → `lo + (r % span)`; result dtype int32 by default |
| `choice(k, a, shape=(), p=None)` | `p is None`: `a[randint(k, shape, 0, len(a))]`. Else `cdf = cumsum(p)`, `r = cdf[-1] * (1 - uniform(k, shape))`, `a[searchsorted(cdf, r)]` (**so `p` need not be normalised**; `p == 0` entries are never selected except through the `searchsorted` left-boundary at `r == 0`) |
| `choice(k, a, shape, replace=False, p=p)` | Gumbel top-k: `g = -gumbel(k, (len(p),)) - log(p)`, `a[argsort(g)[:n]]` |
| `permutation(k, x)` | Fisher–Yates in recent JAX (`independent=True` keyword is used by `kinetix`); older JAX used repeated sort-by-random-key. **Port the one from the JAX version you target and pin the version**, or bit-identical permutations cannot be reproduced. |
| `vmap(f)` over `split(k, n)` | `n` independent draws; index `i` of the split is used for proposal `i` |

`jax.random.uniform(k, ())` (no explicit bounds) = `uniform(0,1)` as a scalar (0-d) array.

### 3.1 Shared building blocks (`ued/util.py`, `jax2d/scene.py`)

#### 3.1.1 `UEDParams` (`ued_state.py`) — the generator hyper-parameters

`@struct.dataclass UEDParams` with defaults (used everywhere unless overridden; the locomotion
generator uses `DEFAULT_UED_PARAMS = replace(floor_prob_normal=0.75, floor_prob_green=0.0,
floor_prob_blue=0.0, floor_prob_red=0.25)`):

| field | default | used by |
|---|---|---|
| `max_shape_size` | 1.0 | `sample_dimensions` (rect half-diagonal cap) |
| `goal_body_opposide_side_chance` | 0.5 | `mutate_add_shape` side biasing |
| `goal_body_size_factor` | 1.0 | `mutate_add_shape` (roles 1, 2) |
| `min_rjoints_bias` | 2 | `mutate_add_connected_shape` (force revolute if fewer) |
| `large_rect_dim_chance` | 0.3 | `sample_dimensions` |
| `large_rect_dim_scale` | 2.0 | `sample_dimensions` |
| `generate_triangles` | False | `mutate_add_shape`, `mutate_add_connected_shape` (`n_vertices ∈ {3,4}` if True) |
| `thruster_power_multiplier` | 2.0 | `mutate_add_thruster` |
| `thruster_align_com_prob` | 0.8 | `mutate_add_thruster` |
| `motor_on_chance` | 0.8 | `mutate_add_connected_shape` |
| `motor_min_speed` / `motor_max_speed` | 0.4 / 3.0 | idem |
| `motor_min_power` / `motor_max_power` | 1.0 / 3.0 | idem |
| `wheel_max_power` | 1.0 | idem (`wheel_power` range `[motor_min_power, wheel_max_power)`) |
| `joint_limit_chance` | 0.4 | idem |
| `joint_limit_max` | π | idem (`min ∈ [-π,0)`, `max ∈ [0,π)`) |
| `joint_fixed_chance` | 0.1 | *unused* (dead field) |
| `fixate_chance_min` / `fixate_chance_max` / `fixate_chance_scale` | 0.02 / 1.0 / 4.0 | `mutate_add_shape` |
| `fixate_shape_bottom_bias` | 0.0 | idem |
| `fixate_shape_bottom_bias_special_role` | 0.6 | idem |
| `circle_max_size_coeff` | 0.8 | `sample_dimensions` |
| `connect_to_fixated_prob_coeff` | 0.05 | `mutate_add_connected_shape` (target weighting) |
| `connect_visibility_min` | 0.05 | idem (visibility test) |
| `connect_no_visibility_bias` | 10.0 | `sample_kinetix_level` proposal bias |
| `add_shape_chance` / `add_connected_shape_chance` / `add_no_shape_chance` | 0.35 / 0.35 / 0.30 | `sample_kinetix_level` |
| `add_thruster_chance` | 0.3 | `sample_kinetix_level` |
| `add_shape_n_proposals` | 8 | `sample_kinetix_level` (forced to 1 if `P+C ≤ 7`) |
| `floor_prob_normal/green/blue/red` | 0.9 / 0.0 / 0.02 / 0.08 | floor role |

#### 3.1.2 `sample_dimensions(rng, static, is_rect, ued, max_shape_size=None)`

```
if max_shape_size is None: max_shape_size = static.max_shape_size        # 2
min_rect_size = 0.05 ; min_circle_size = 0.1
cap_rect = max_shape_size / 2 / sqrt(2)
cap_circ = max_shape_size / 2 * ued.circle_max_size_coeff
rng, k = split(rng)
u  = uniform(k, (2,))                                    # ALWAYS drawn
half_dimensions = select(is_rect, u, zeros(2)) * (cap_rect - min_rect_size) + min_rect_size
rng, k1, k2 = split(rng, 3)
axis  = randint(k1, (), 0, 2)
scale = select(uniform(k2) < ued.large_rect_dim_chance, ued.large_rect_dim_scale, 1.0)
half_dimensions *= ones(2).at[axis].set(scale)
vertices = [ h*[1,1], h*[1,-1], h*[-1,-1], h*[-1,1] ]     # clockwise from top-right
rng, k = split(rng)
r = uniform(k)
radius = select(is_rect, 0.0, r) * (cap_circ - min_circle_size) + min_circle_size
return (vertices, half_dimensions, radius)
```

Consequences worth encoding as tests: rectangles always get `radius == min_circle_size == 0.1`
(and it is junk), circles always get `half_dimensions == (0.05, 0.05)` (scaled) and those junk
`vertices` are written into the circle record. `half_dimensions` are *half extents*: width
`2*hw ∈ [0.1, …]`.

Note the **two distinct rectangle vertex orders** in the codebase: `sample_dimensions` emits
`(h,−h)` second (clockwise from top-right), `jax2d.scene.add_rectangle_to_scene` emits
`(−hw,hh),(hw,hh),(hw,−hh),(−hw,−hh)` (clockwise from top-left). Both are valid for the engine;
do not "canonicalise" them if you want byte-equality with shipped/generated data.

#### 3.1.3 Random points on a shape

```
random_position_on_triangle(rng, vertices):
    rng,a,b = split(rng,3); f1=uniform(a); f2=uniform(b)
    return v0 + sqrt(f1) * (-v0 + v1 + f2*(v2 - v1))          # uniform over the triangle
random_position_on_rectangle(rng, vertices):
    rng,a,b = split(rng,3); f1=uniform(a); f2=uniform(b)
    return (min_x + f1*(max_x-min_x), min_y + f2*(max_y-min_y))   # over the vertex bbox
random_position_on_polygon(rng, vertices, n_vertices, static):
    assert max_polygon_vertices <= 4
    return n_vertices <= 3 ? triangle : rectangle              # lax.select, both are evaluated
random_position_on_circle(rng, radius, on_centre_chance):
    k0,k1,k2 = split(rng,3)
    on_centre = uniform(k0) < on_centre_chance
    theta = uniform(k1)*2π ; r = uniform(k2)*radius
    return on_centre ? (0,0) : (r cosθ, r sinθ)
```

#### 3.1.4 Roles

```
count_roles(state, static, role, include_static_polys=True):
    act = state.polygon.active ; if not include: act[:SF] = False
    return sum((state.polygon_shape_roles == role) * act)
         + sum((state.circle_shape_roles  == role) * state.circle.active)

get_role(rng, state, static, initial_p=(1,1,1,1)):
    needs_ball = count_roles(…,1) == 0 ; needs_goal = count_roles(…,2) == 0
    needs_lava = count_roles(…,3) == 0
    other = (not needs_ball) and (not needs_goal)
    p = initial_p * [other, needs_ball, needs_goal, other * needs_lava / 3]
    return choice(rng, [0,1,2,3], p=p)
```

Role invariants this enforces: at most one role-1 shape and at most one role-2 shape ever exist;
role 3 is only sampled once `1` and `2` exist, at rate `initial_p[3]/3` relative to the others;
role 0 is only available once both 1 and 2 exist. `initial_p` is used by
`mutate_add_connected_shape` to forbid certain roles next to a jointed neighbour.

#### 3.1.5 Occupancy predicates

```
is_space_for_shape(state)          = count(not concat(polygon.active, circle.active)) > 0
is_space_for_joint(state)          = count(not joint.active) > 0
are_there_shapes_present(state)    = sum(concat(active).at[:SF].set(False)) > 0
free_polygon_slot(state)  = argmin(polygon.active)        # first False slot
free_circle_slot(state)   = argmin(circle.active)
free_joint_slot(state)    = argmin(joint.active)
free_thruster_slot(state) = argmin(thruster.active)
```

`argmin` over booleans returns the *first* `False` slot, i.e. allocation is lowest-free-index.

#### 3.1.6 Low-level adders

```
add_rigidbody_to_state(state, env, static, position, vertices, n_vertices, radius,
                       shape_role, density=1, is_circle=False):
    body = RigidBody(position, velocity=0, inverse_mass=1, inverse_inertia=1, rotation=0,
                     angular_velocity=0, radius, active=True, friction=1.0, vertices,
                     n_vertices, collision_mode=1, restitution=0)
    idx  = argmin(target.active)
    cond(count(not active) > 0, do_add, noop):
        target[idx] = body ; target_densities[idx] = density ; target_roles[idx] = role
        collision_matrix = calculate_collision_matrix(static, joint)
        state = recalculate_mass_and_inertia(state, static, polygon_densities, circle_densities)
```

`recalculate_mass_and_inertia` (jax2d) recomputes `inverse_mass`/`inverse_inertia` from geometry
and density *only for bodies whose current `inverse_mass`/`inverse_inertia` is non-zero*, and
re-centres polygon vertices/position on the centroid (`pos_diff`). This is what keeps fixated
bodies fixated after any geometric edit.

```
add_rectangle_to_state(state, env, static, position, width, height, role, density=1)
    → add_rigidbody_to_state(…, rectangle_vertices((w,h)/2), n_vertices=4, radius=0, is_circle=False)
add_circle_to_state(state, env, static, position, radius, role, density=1)
    → add_rigidbody_to_state(…, vertices=(0,0), n_vertices=0, radius, is_circle=True)
add_thruster_to_object(state, env, static, shape_index, rotation, colour, power_multiplier):
    cond(shape.active and free thruster slot):
        Thruster(object_index=shape_index, active=True, relative_position=(0,0),
                 rotation=rotation,
                 power = 1/max(shape.inverse_mass,→1 if 0) * power_multiplier,
                 global_position = select_shape(state, shape_index).position)
        thruster[idx] = t ; thruster_bindings[idx] = colour
```

#### 3.1.7 Dummy physics step (`make_do_dummy_step`)

```
do_dummy_step(state):
    gravity0, cm0 = state.gravity, state.collision_matrix
    state = state with gravity = 0, collision_matrix = False (all)     # `cm & (not zero_collisions)`
    state = PhysicsEngine(static).step(state, env_params, zeros(J + T))   # one substep, zero actions
    state = state with gravity = gravity0, collision_matrix = cm0
    state = state with all polygon/circle velocities and angular velocities = 0
    return state
```

Used 5× after `mutate_change_shape_size` and `mutate_change_shape_rotation` to re-seat overlapping
geometry and recompute joint anchor errors.

#### 3.1.8 Collision counting used by proposal selection

`PhysicsEngine.calculate_collision_manifolds(state) -> (rr, cr, cc)` (see spec 01). Count metric:

```
n_rr(p) = sum(rr.active)          # rr.active has shape (nrr, 2)
n_cr(p) = sum(cr.active)          # (ncr,)
n_cc(p) = sum(cc.active)          # (ncc,)
score(p) = n_rr + n_cr + n_cc (+ bias)
```

### 3.2 `sample_kinetix_level` — the reference "random Kinetix level" distribution

`kinetix/environment/ued/distributions.py::sample_kinetix_level(rng, engine, env_params,
static_env_params, ued_params)` — jitted with `static_argnums=(1,3,4)`.

Exact algorithm (RNG threading explicit; `K = split(_rng, 12)`):

```
rng, _rng = split(rng) ; K = split(_rng, 12)
small_force_no_fixate = (P + C <= 7)                       # true for size `s`
n_prop = (P + C <= 7) ? 1 : ued.add_shape_n_proposals      # 8 normally
state = create_empty_env(static)                           # static scene at slots 0..3

# (1) floor colour
floor_colour = choice(K0, 0..3, p=[floor_prob_normal, floor_prob_green,
                                   floor_prob_blue, floor_prob_red])
state.polygon_shape_roles[0] = floor_colour

# (2) exactly two "goal-ish" shapes: green-ish then blue-ish; not both fixated
force_green_no_fixate = (uniform(K1) < 0.5) OR (state.polygon_shape_roles[0] == 2)
state = add_filtered_shape(K2, state, force_no_fixate = force_green_no_fixate)
state = add_filtered_shape(K3, state, force_no_fixate = NOT force_green_no_fixate)

# (3) force at least one controllable dimension
forced_control = [[0,1],[1,0],[1,1]][ randint(K4, (), 0, 3) ]     # (force_thruster, force_motor)
state = force_motor ? add_filtered_connected_shape(K5, state, force_rjoint=True)
                    : add_filtered_shape(K6, state)
state = force_thruster ? mutate_add_thruster(K7, state, …) : state

# (4) fill the remaining shape budget
n_shapes_to_add = P + C - 3 - SF              # s:0  m:2  l:9  locomotion:5
for k in split(K8, n_shapes_to_add):
    rng, _rng = split(k) ; S = split(_rng, 3)
    t = choice(S0, 0..2, p=[add_connected_shape_chance, add_shape_chance, add_no_shape_chance])
    switch t: 0 → add_filtered_connected_shape(S1, state)
              1 → add_filtered_shape(S2, state)
              2 → state

# (5) add thrusters up to the budget
for k in split(K9, T - 1):
    rng, _rng = split(k) ; S = split(_rng, 3)
    if uniform(S0) < add_thruster_chance: state = mutate_add_thruster(S1, state, …)

# (6) remove left/right bias by swapping roles 1 and 2
do_swap = (uniform(K10) < 0.5) AND (state.polygon_shape_roles[0] == 0)
if do_swap: for every shape: role = 1 ↔ 2, others unchanged
return permute_state(K11, state, static)      # entity order randomised (§1.12)
```

The two proposal-selection helpers (both take `n_prop` independent mutation proposals and keep the
one with the fewest collisions):

```
add_filtered_shape(rng, state, force_no_fixate):
    rng, _rng = split(rng) ; RS = split(_rng, n_prop)
    props = vmap(mutate_add_shape)(RS, state, …, force_no_fixate = force_no_fixate OR small_force_no_fixate)
    return pick_least_collisions(props)

add_filtered_connected_shape(rng, state, force_rjoint=False):
    rng, _rng = split(rng) ; RS = split(_rng, n_prop)
    (props, valid) = vmap(mutate_add_connected_shape)(RS, state, …, force_rjoint)
    bias = (1 - valid) * connect_no_visibility_bias        # 0 if visible, 10 if degenerate
    return pick_least_collisions(props, bias)

pick_least_collisions(props, bias=None):
    (rr,cr,cc) = vmap(calculate_collision_manifolds)(props)
    score = sum(rr.active) + sum(cr.active) + sum(cc.active) (+ bias)
    return tree-index(props, argmin(score))                # first minimum wins
```

Invariants maintained by this distribution: 4 static fixtures; exactly one green (role 1) and one
blue (role 2) shape (they are the first two added and `get_role` forbids duplicates — the second
add may take role 0 or 3 if it is blocked, so "exactly one" holds only as "at most one"); at least
one motor or thruster is controllable by construction (step 3); the level is
collision-light by proposal selection; entity order is canonicalised.

Budget notes: `n_shapes_to_add` can be 0 (size `s`), and for `s` `n_prop = 1` and fixating is
disabled for all shapes added through `add_filtered_shape`.

### 3.3 Mutators (`ued/mutators.py`)

Common signature: `f(rng, state, env_params, static_env_params, ued_params, **flags) -> EnvState`
(all are `jax.jit(..., static_argnums=(3,4))`, i.e. the params are compile-time constants). Every
mutator is a **no-op** (returns `state` unchanged) when its precondition fails, implemented with
`jax.lax.cond` — so the RNG is consumed identically either way (each branch takes the same key).

Every mutator that changes geometry/occupancy ends by recomputing the collision matrix and/or
masses, as noted.

#### 3.3.1 `mutate_add_shape(rng, state, …, force_no_fixate=False)`

Precondition: `is_space_for_shape(state)`. RNG: `rng,_rng = split(rng)`, `R = split(_rng, 9)`.

| idx | draw |
|---|---|
| R0 | `choice([True,False], p=[space_for_rect, space_for_circle])` → `is_rect` |
| R1 | `get_role(...)` → role |
| R2 | `sample_dimensions(is_rect, ued, max_shape_size = [1, goal_body_size_factor, goal_body_size_factor, 1][role] * ued.max_shape_size)` |
| R3 | if `generate_triangles`: `choice([3,4])` → `n_vertices` (else 4) |
| R4 | `uniform() < goal_body_opposide_side_chance` → use side-biased x-range |
| R5 | `uniform((2,))` → position in the (possibly role-biased) box |
| R6 | `uniform()*2π` → rotation |
| R7 | `uniform() < fixate_chance` → fixated (unless `force_no_fixate`) |
| R8 | `uniform() < bottom_bias` → move fixated shape down by half a screen if in the upper half |

Position box: `w = screen_dim[0]/pixels_per_unit = 5`, `h = 5`;
`largest = max(√2·hw, √2·hh, radius)`, `min_x = largest`, `max_x = 5 - largest`,
`min_y = largest + 0.4`, `max_y = 5 - largest` (the `+0.4` keeps new shapes above the floor).
If the R4 coin fires, the box is narrowed to one half per role: role 1 → `x ∈ [min_x, 5/2]`,
role 2 → `x ∈ [5/2 + min_x, max_x]`, roles 0/3 → unchanged.
`fixate_chance = min(fixate_chance_min + (1/inverse_mass)*fixate_chance_scale, fixate_chance_max)`
(so *lighter* shapes are more likely to be fixated, and `inverse_mass = 1/mass` with density 1).
`bottom_bias = fixate_shape_bottom_bias + fixate_shape_bottom_bias_special_role*(role != 0)`
(0.0 for role 0, 0.6 otherwise); if the shape is fixated, the coin fired and
`position.y >= 2.5`, then `position.y -= 2.5`.
Finally: `inverse_mass *= (1 - is_fixated)`, `inverse_inertia *= (1 - is_fixated)`, write the
record into the free polygon *or* circle slot (selected by `select`, so both slots are written with
the same body and one is discarded), then `recalculate_mass_and_inertia`.

#### 3.3.2 `mutate_add_connected_shape(rng, state, …, force_rjoint=False) -> (state, valid)`

Precondition: `is_space_for_shape AND are_there_shapes_present AND is_space_for_joint`. RNG:
`R = split(_rng, 21)`. This is the most intricate mutator; it adds a shape *and* a joint, and
returns a boolean `valid` telling the caller whether the two shapes can both be seen from the joint
(used as a proposal bias only — the mutation is **not** undone when invalid).

Target selection (which existing shape to attach to):

```
p_rect   = active polygon mask, with slots < SF cleared, * 1.0
p_circle = active circle mask * 1.0
p_rect  *= (inverse_mass == 0) ? connect_to_fixated_prob_coeff (0.05) : 1.0     # fixated are unlikely targets
p_circle*= same
# number of joints already incident to each shape:
rect_connections[k]   = #{active joints with a_index=k or b_index=k, k < P}
circle_connections[k] = #{active joints with a_index=P+k or b_index=P+k}
p_rect   *= max((-rect_connections + 2)/2, 0)      # a rect may have at most 2 connections
p_circle *= (circle_connections == 0)              # a circle may have at most 1
target_is_rect_p = [P_active > SF, C_active > 0] ; target_is_rect_p[1] *= (sum(p_circle) > 0)
is_target_rect = choice(R0, [True,False], p=target_is_rect_p) OR (no space for a new rect)
is_rect        = choice(R1, [True,False], p=[space_for_rect, space_for_circle]) OR
                 (not is_target_rect AND space_for_rect)   # fall back to a rect if that's all we can add
if sum(p_rect)==0:   p_rect   = polygon.active       (fallback so the choice is well-defined)
if sum(p_circle)==0: p_circle = circle.active
target_index = choice(R8, arange(P), p=p_rect)  if is_target_rect
               choice(R9, arange(C), p=p_circle) otherwise
```

New shape and joint:

```
(half dims, vertices, radius) = sample_dimensions(R2, …, max_shape_size = ued.max_shape_size)
n_vertices  = generate_triangles ? choice(R3,[3,4]) : 4
rotation    = uniform(R4)*2π
inverse_mass/inverse_inertia from density 1 (never fixated)
a local anchor: local_pos  = is_rect ? random_position_on_polygon(R6, new vertices)
                                    : random_position_on_circle(R7, radius, on_centre=1.0)  # centre
a target anchor: target_pos = is_target_rect ? random_position_on_polygon(R10, target vertices,
                                                                          target n_vertices)
                                             : random_position_on_circle(R11, target radius, 1.0)
global_joint_pos = target.position + R(target.rotation) @ target_pos
new.position     = global_joint_pos - R(rotation) @ local_pos
# re-centre the rectangle on its centroid (RigidBody vertices are centroid-relative):
(new.position, local_pos, vertices) += / -= pos_diff   (only for rectangles; pos_diff from
                                                       calc_inverse_mass_polygon)
is_rjoint = (uniform(R5) < 0.5) OR force_rjoint OR (active revolute joints < min_rjoints_bias=2)
new role:  initial_p = [1,1,1,1] then, with target_role = role of the target shape,
           target_role == 0 → unchanged
           target_role ∈ {1,2} → zero out index (3-target_role) and index 3
           target_role == 3 → zero out indices 1 and 2
           role = get_role(R12, …, initial_p)
# unified indices, then keep a_index < b_index by swapping (anchors and the two shapes swap with it)
a_index = new_local_index + (is_rect ? 0 : P) ; b_index = target_index + (is_target_rect ? 0 : P)
if a_index > b_index: swap(a,b), swap(local anchors), swap(shape_a, shape_b)
motor_on        = uniform(R13) < motor_on_chance                       (0.8)
motor_binding   = randint(R14, (), 0, MB)
joint_rotation  = shape_b.rotation - shape_a.rotation                  # fixed-joint angle
motor_speed     = uniform(R15, [motor_min_speed, motor_max_speed))      (0.4, 3.0)
motor_power_raw = uniform(R16, [motor_min_power, motor_max_power))      (1.0, 3.0)
wheel_power     = uniform(R20, [motor_min_power, wheel_max_power))      (1.0, 1.0)  ⇒ always 1.0
motor_power     = (is_rect AND is_target_rect) ? motor_power_raw : wheel_power
has_limits      = (uniform(R17) < joint_limit_chance) AND is_rect AND is_target_rect
min_rotation    = uniform(R18, [-joint_limit_max, 0)) * has_limits
max_rotation    = uniform(R19, [ 0, joint_limit_max)) * has_limits
write polygon-or-circle slot, joint slot (revolute record if is_rjoint else fixed record),
    slot roles, motor_bindings[joint_slot] = motor_binding
collision_matrix = calculate_collision_matrix(static, joint)
state = recalculate_mass_and_inertia(…)
```

The fixed-joint record uses `rotation = joint_rotation`, `is_fixed_joint = True`, all motor fields
zeroed/False. The revolute record uses `is_fixed_joint = False`, `rotation = 0`, the motor fields
above.

`valid` (the visibility test) — "assuming free 360° rotation about the joint, are both shapes at
least partially outside each other":

```
min_rect_dist(rect, p)  = min(half_width - |p.x|, half_height - |p.y|)         # signed: >0 inside
max_rect_dist(rect, p)  = sqrt(max(|hw-p.x|,|-hw-p.x|)^2 + max(|hh-p.y|,|-hh-p.y|)^2)
is_small_showing(small, big, small_p, big_p):
    small_poly, big_poly = small < P, big < P
    CC → False
    CR → min_rect_dist(big, big_p) + connect_visibility_min < radius(small)     # circle outside rect
    RC → max_rect_dist(small, small_p) > radius(big) + connect_visibility_min
    RR → max_rect_dist(small, small_p) > min_rect_dist(big, big_p) + connect_visibility_min
valid = is_small_showing(new, target, local_pos, target_pos)
      & is_small_showing(target, new, target_pos, local_pos)
```

(`CR` is only evaluated on the circle branch where `small_idx - P` indexes the circle array; the
other branches' terms are computed but discarded by `lax.select`, so a port must keep the same
branch structure only for numerical-safety reasons, not for RNG.)

`mutate_add_connected_shape_proper(...)` is a thin wrapper returning `[0]` (state only).

#### 3.3.3 `mutate_remove_shape`

Precondition `sum(can_remove_mask) > 0` where `can_remove_mask = concat(polygon.active,
circle.active)` with slots `< SF` cleared. RNG: `split(_rng,2)`, uses `R0`.
`idx = choice(R0, arange(N), p=can_remove_mask)`; sets that shape `active = False`; then
deactivates every joint with `a_index == idx or b_index == idx` and every thruster with
`object_index == idx`; recomputes the collision matrix. (Masses are *not* recomputed; the record's
geometry stays, so a later re-activation would restore it verbatim.)

#### 3.3.4 `mutate_remove_joint`

Precondition `sum(joint.active) > 0`. `idx = choice(R0, arange(J), p=joint.active)`; sets
`joint.active[idx] = False`; recomputes the collision matrix.

#### 3.3.5 `mutate_swap_role`

Precondition: at least two distinct roles among the non-fixture active shapes
(`(count_roles(role) > 0 for role in 0..3).sum() > 1`, fixtures excluded). RNG `split(_rng,2)`.
`a = choice(R0, arange(N), p=active_mask_with_fixtures_cleared)`; `p' = where(all_roles ==
all_roles[a], 0, p)`; `b = choice(R1, arange(N), p=p')`; then roles of `a` and `b` are exchanged
(roles are read from `concat(polygon_shape_roles, circle_shape_roles)` and written back per type).
Note the assignment loop writes `(a, role_b)` and `(b, role_a)` — i.e. a plain swap.

#### 3.3.6 `mutate_toggle_fixture`

Precondition: some non-fixture active shape. `idx = choice(R0, arange(N), p=active_mask)`.
`was_fixed = (inverse_inertia[idx] == 0)`; sets **both** `inverse_mass` and `inverse_inertia` to
`float(was_fixed)` (1.0 if it was fixed, 0.0 otherwise), then `recalculate_mass_and_inertia`
(which restores geometry-derived mass for the un-fixated case). This is the only mutator that
fixates/unfixates deterministically.

#### 3.3.7 `mutate_add_thruster`

Precondition: `sum(can_add_mask) > 0 AND sum(not thruster.active) > 0`, where
`can_add_mask = active AND inverse_mass != 0` (no thrusters on fixated bodies). RNG
`R = split(_rng, 10)`.

| idx | draw |
|---|---|
| R0 | `choice(arange(N), p=can_add_mask)` → attached shape |
| R1/R2 | attachment point: polygon → `random_position_on_polygon(R1, shape.vertices, shape.n_vertices)`; circle → `random_position_on_circle(R2, radius, on_centre=0.0)` |
| R3 | direction-to-CoM sign: `((uniform(R3) > 0.5)*2 - 1) * local_pos`; if the norm is 0 use `(1,0)` |
| R4 | `uniform(R4) < thruster_align_com_prob` → thrust along `atan2(d.y, d.x)` |
| R5 | else `uniform(R5)*2π` |
| R6 | `power_scale = uniform(R6)*1.5 + 0.5` |
| R7 | `colour = randint(R7, (), 0, TB)` |

`power = (1/(inverse_mass==0 ? 1 : inverse_mass)) * thruster_power_multiplier * power_scale` —
i.e. **force per unit mass is constant**, so heavy bodies get proportionally stronger thrusters.
`global_position = shape.position + R(shape.rotation) @ local_pos`. Written to the first free
thruster slot with `thruster_bindings[idx] = colour`.

#### 3.3.8 `mutate_remove_thruster`

Precondition `sum(thruster.active) > 0`. `idx = choice(R0, arange(T), p=thruster.active)`; sets
`active=False`.

#### 3.3.9 `mutate_change_gravity`

RNG `split(_rng,2)`: `gravity = uniform(R0) < 0.5 ? (0, -9.8) : (0, uniform(R1, -9.8, 0))`.
Not part of `make_mutate_env`'s mixture (it is only in `ALL_MUTATION_FNS`), but part of the public
API.

#### 3.3.10 `mutate_change_shape_size` (factory: `make_mutate_change_shape_size(env, static)`)

Precondition: some non-fixture active shape. RNG `R = split(_rng, 10)`; uses `R0` (shape choice),
`R1` (`sample_dimensions`). Steps:

```
idx = choice(R0, arange(N), p=active_non_fixture_mask)
(vertices_new, _, radius_new) = sample_dimensions(R1, static, is_rect, ued, ued.max_shape_size)
# scale factor is derived from the new/old *top-left* vertex, where "top-left" = argmin(x*100 + y)
j_new = argmin(vertices_new[:,0]*100 + vertices_new[:,1])
j_old = argmin(state.polygon.vertices[idx,:,0]*100 + state.polygon.vertices[idx,:,1])
scale_rect   = vertices_new[j_new] / state.polygon.vertices[idx, j_old]      # per-axis
scale_circle = radius_new / state.circle.radius[idx - P]
scale = is_rect ? scale_rect : (scale_circle, scale_circle)
# joints anchored on the scaled shape keep their relative anchor proportionally:
for each joint: if a_index == idx: a_relative_pos *= scale ; if b_index == idx: b_relative_pos *= scale
polygon.vertices[idx] *= scale_rect   (rects) ; circle.radius[idx-P] = radius_new (circles)
run do_dummy_step 5 times
recalculate_mass_and_inertia(…)
```

(A circle's `scale_rect` can be `0/0`; it is discarded by `select`.)

#### 3.3.11 `mutate_change_shape_location`

Precondition: some non-fixture active shape. RNG `split(_rng,10)`; uses `R0` (shape), `R1` (delta).
`delta = uniform(R1,(2,)) - 0.5` ∈ [−0.5, 0.5)². The **whole connected component moves together**:

```
mask = (state.collision_matrix[idx] == 0)              # shapes that cannot collide with idx
mask[:SF] = False                                       # fixtures never move
positions' = positions + delta * mask
# then clamp back into the world box:
min_x/max_x/min_y/max_y over active non-fixture shapes (vertices for rects, ±radius for circles)
oob_left  = max(0, -min_x) ; oob_right = max(0, max_x - 5)
oob_down  = max(0, 0.4 - min_y) ; oob_up = max(0, max_y - 5)
positions = positions' + [oob_left - oob_right, oob_down - oob_up] * mask
recalculate_mass_and_inertia(…)
```

Note the world box is `x ∈ [0,5]`, `y ∈ [0.4,5]` (`screen_dim/pixels_per_unit`, floor at 0.4).

#### 3.3.12 `mutate_change_shape_rotation` (factory)

Precondition: some non-fixture active shape. RNG `split(_rng,10)`; uses `R0` (shape),
`R1` (`uniform()*π/2`). Rotates the chosen shape by `+delta`; fixed joints incident to it get
their stored `rotation` adjusted (`-delta` if it is body `a`, `+delta` if it is body `b`) so the
assembly stays welded; then 5 dummy steps and `recalculate_mass_and_inertia`.

### 3.4 `make_mutate_env` — the PLR/ACCEL edit distribution

`kinetix/environment/ued/ued.py::make_mutate_env(static, env_params, ued_params) -> mutate_level`.
Each call applies `n` (default 1) i.i.d. edits, each:

```
rng, _rng, _rng2 = split(rng, 3)
# feasibility mask
any_rects_left   = count(not polygon.active) > 0
any_circles_left = count(not circle.active)  > 0
any_joints_left  = count(not joint.active)   > 0
any_thrust_left  = count(not thruster.active)> 0
has_any_thrusters= count(thruster.active) > 0
can_do_add_shape = any_rects_left | any_circles_left
can_do_add_joint = can_do_add_shape & any_joints_left

mutations = [add_shape, add_connected_shape_proper, remove_joint, remove_shape, swap_role,
             add_thruster, remove_thruster, toggle_fixture, change_size, change_location,
             change_rotation]
probs     = [can_do_add_shape, can_do_add_joint, 0.0, 0.0, 1.0, any_thrust_left,
             has_any_thrusters, 0.1, 1.0, 1.0, 1.0]
index = choice(_rng, arange(11), p=probs)          # p is NOT normalised (jax divides by sum)
level = switch(index, mutations)(_rng2, level)
```

Fixed weight table (before masks): add_shape 1, add_connected_shape 1, remove_joint **0**,
remove_shape **0**, swap_role 1, add_thruster 1, remove_thruster 1, toggle_fixture 0.1,
change_size 1, change_location 1, change_rotation 1. `remove_joint`/`remove_shape` are disabled in
this mixture (they are enabled only via the standalone API). Note the *masked* weights make
`add_shape`/`add_connected_shape` impossible once the corresponding slots are exhausted, and
`add_thruster` impossible with no free thruster slot.

### 3.5 `create_vmapped_filtered_distribution` — the "level filter"

`distributions.py`. Wraps any level sampler with a reject-sampling pass that removes levels that a
no-op policy solves. Called through `make_vmapped_filtered_level_sampler` (`ued.py`), which reads
`config["filter_levels"]`, `config["level_filter_sample_ratio"]`, `config["level_filter_n_steps"]`
(defaults `True`, `2`, `64` from `configs/learning/ppo-base.yaml`) and
`config["env_size_name"]`.

```
if filter_levels and level_filter_n_steps > 0:
    n_unfiltered = level_filter_sample_ratio * n_samples                 # 2 * n
    rng, _rng = split(rng) ; RS = split(_rng, n_unfiltered)
    unfiltered = vmap(level_sampler)(RS)
    rng, _rng = split(rng) ; LRS = split(_rng, n_unfiltered)
    _, wrapped = vmap(env.reset)(LRS, env_params, unfiltered)             # LogEnvState
    rng, _rng = split(rng) ; SRS = split(_rng, level_filter_n_steps)
    scan n_steps times, each step:
        rng, _rng = split(rng) ; AR = split(_rng, n_unfiltered)
        action = zeros(int32)                     # no-op action for every env
        obs, states, reward, done, info = vmap(env.step)(AR, states, action, env_params, start_state)
    done_idx    = argmax(done, axis=0)            # first done per level (0 if never done)
    done_reward = rewards[done_idx, arange(n_unfiltered)]
    solved      = done_reward > 0.5               # "a no-op policy solved it"
    p = solved*0.001 + (1-solved)*1.0 ; p /= sum(p)
    idx = choice(_rng, arange(n_unfiltered), shape=(n_samples,), replace=False, p=p)   # Gumbel top-k
    levels = tree-index(unfiltered, idx) ; return (levels, LRS[idx])
else:
    rng, _rng = split(rng) ; RS = split(_rng, n_samples)
    return (vmap(level_sampler)(RS), RS)
```

`env_params`, `env` are the *training* env (same static params as `level_sampler`). The
down-weighting is 1/1000 for levels that a no-op rollout solved. Note `replace=False` uses JAX's
Gumbel-top-k `choice`, so the selection is *weighted sampling without replacement*.

### 3.6 `create_random_starting_distribution` (ACCEL "start from empty")

`distributions.py`. Used only by `experiments/plr.py` when `ued.use_accel and accel_start_from_empty`.
It is **dead/broken in this snapshot**: it calls `create_empty_env(env_params, static_env_params)`
while the function takes a single argument, so it raises `TypeError` the first time it runs
(`kinetix/environment/ued/ued.py::test_ued` has the same stale call). Documented here for
completeness only:

* overrides `ued_params` to `goal_body_size_factor=2.0, thruster_power_multiplier=2.0,
  max_shape_size=0.5`, plus a 5 %-probability alternative parameter set
  `max_shape_size = static.max_shape_size, goal_body_size_factor = 1.0` drawn per added shape;
* adds two shapes (`mutate_add_shape`), optionally a forced motor (`mutate_add_connected_shape_proper
  (force_rjoint=True)`) and thruster (`mutate_add_thruster`) when `controllable=True`;
* `permute_state(split(_rng,15)[7], …)`; splits use indices 0,1 (shapes), 2 (forced control),
  3 (motor), 4 (thruster notes it uses the *unedited* `ued_params`), 7 (permute).

### 3.7 Reset-function factory

`make_reset_fn_from_config(config, env_params, static_env_params, physics_engine=None, ued_params=None)`
→ `reset(rng) -> EnvState`:

| `train_level_mode` | reset function |
|---|---|
| `list` | `make_reset_fn_list_of_levels(config["train_levels_list"], static)`: loads the list via `load_evaluation_levels` (so **all levels are expanded to the max capacity of the list**), then `rng,_rng = split(rng); idx = randint(_rng, (), 0, len(levels)); return tree-index(levels, idx)` |
| `locomotion` | `make_reset_fn_custom_distribution("locomotion", env, static, fn_kwargs=dict(ued_params=ued_params))` — jitted `sample_locomotion_level(rng, env, static, ued_params=…)` (§3.8) |
| `random` | `make_reset_fn_sample_kinetix_level` → `sample_kinetix_level(rng, PhysicsEngine(static), env, static, ued)` (§3.2) |
| `random_all` | sample a size `∈ {s,m,l}` (`rng,_rng = split(rng); randint(_rng, (), 0, 3)`), sample at that size's static params, then `expand_env_state(level, static_env_params)` to the training capacity |
| `dummy` | `create_empty_env(static)` (ignores `rng`) |
| anything else | `ValueError` |

`get_randomly_sampled_eval_levels(config, env_params, static_env_params, env, n)`
(`kinetix/util/train_utils.py`) builds the "sampled" evaluation set deterministically:

```
reset = make_reset_fn_from_config(config | {"train_level_mode": "random"}, …)
sampler = make_vmapped_filtered_level_sampler(reset, …, config, env)
return sampler(PRNGKey(100), n)                 # fixed seed, so the same 512 levels always
```

Used with `n = 512` (ppo, sfl, offline_bc) / `200` (plr) and `level_names = ["DR/000", …]`.

### 3.8 `sample_locomotion_level` — the locomotion distribution

`locomotion_distribution.py`. Signature (all keyword arguments are part of the distribution
definition; defaults shown):

```
sample_locomotion_level(rng, env_params, static_env_params, ued_params=None,
    random_motors=False, body_rotation_range=0.0,
    body_dimension_sampling_range_ratio=0.5, leg_dimension_sampling_range_ratio=0.5,
    ankle_dimension_sampling_range_ratio=0.5,
    body/leg/ankle_dimension_sampling_range_ratio_exclude=None,
    body_dimension_default=(0.6, 0.2), leg_dimension_default=(0.1, 0.3),
    ankle_dimension_default=(0.1, 0.2),
    do_permute_state=False, add_ankles=True,
    num_random_legs_min=1, num_random_legs_max=1,
    friction_default=1.0, density_default=1.0,
    density_absolute_range=0.0, friction_absolute_range=0.0,
    density/friction_absolute_range_exclude=None,
    ensure_leg_dims_equal=False, ensure_ankle_dims_equal=False,
    ensure_limb_thickness_equal=False, fix_goal_position=False)
```

Constants: `SCENE_WIDTH = 5.0`, `DEFAULT_UED_PARAMS` (floor 0.75 normal / 0.25 red), goal radius
`0.3`, goal `y = 1.0`, goal `x ∈ [2.0, 0.9·5 = 4.5)`, ground height `0.4`, min gap above ground
`0.1`, min distance from wall `0.2`, joint `motor_power = 3.0`, joint limits `±π/4`, initial leg
splay `∓π/8`.

Exact RNG threading:

```
state = create_empty_env(static)                                    # 4 fixtures + zeros

rng, k = split(rng)
should_swap_goal_agent = uniform(k) < 0.5
maybe_swap_position(p) = p with p.x ∈ {x, 5 - x}                    # mirror in x about 2.5

sample_friction_density_kwargs(k):                                  # k -> (friction, density)
    kf, kd = split(k)
    friction = sample_uniform(kf, friction_default ± friction_absolute_range, [exclude band])
    density  = sample_uniform(kd, density_default  ± density_absolute_range,  [exclude band])

# --- torso
get_dims(default, ratio, ratio_exclude) = k -> sample_uniform(k, default*(1±ratio),
                                                             excluding default*(1±ratio_exclude))
rng, k_pos, k_dims, k_rot = split(rng, 4)
body_center      = maybe_swap_position(sample_uniform(k_pos, (0,0), (0,0)))   # ⇒ (0,0) or (5,0)
body_dimensions  = body_dims_fn(k_dims)                                       # (w,h), default (0.6,0.2)
body_rotation    = sample_uniform(k_rot, -body_rotation_range, +body_rotation_range)
state, (poly_idx, global_idx) = scene.add_rectangle_to_scene(
        state, static, position=body_center, dimensions=body_dimensions,
        rotation=body_rotation, fixated=False)                                # density 1, friction 1
state.polygon_shape_roles[poly_idx] = 1                                       # torso is GREEN
body = AugmentedRigidbody(select_shape(global_idx), global_index=global_idx)

# --- legs and ankles
rng, k_legs, k_ankles = split(rng, 3)
leg_dims   = vmap(get_leg_dims_fn)(split(k_legs, 2))                          # default (0.1,0.3)
ankle_dims = vmap(get_ankle_dims_fn)(split(k_ankles, 2))                      # default (0.1,0.2)
if ensure_leg_dims_equal:   leg_dims[1]   = leg_dims[0]
if ensure_ankle_dims_equal: ankle_dims[1] = ankle_dims[0]
if ensure_limb_thickness_equal: leg_dims[:,0] = leg_dims[0,0]; ankle_dims[:,0] = leg_dims[0,0]

rng, k = split(rng)
motor_bindings = random_motors ? randint(k, (4,), 0, MB-1)   # NOTE: maxval MB-1, so never 3
                               : [0,1,2,3]

rng, k = split(rng) ; KFD = split(k, 4)                          # one (friction,density) per limb
state, left_leg  = add_poly_connection(state, static, body, leg_dims[0],
                       parent_offset="left", child_offset="top", relative_rotation=-π/8,
                       motor_binding=motor_bindings[0],
                       joint_kwargs={motor_power: 3.0}, poly_kwargs=sample_fd(KFD[0]))
state, right_leg = add_poly_connection(…, body, leg_dims[1], "right", "top", +π/8,
                       motor_bindings[1], poly_kwargs=sample_fd(KFD[1]))
if add_ankles:
    state, left_ankle  = add_poly_connection(…, left_leg,  ankle_dims[0], "bottom","top", 0,
                           motor_bindings[2], poly_kwargs=sample_fd(KFD[2]))
    state, right_ankle = add_poly_connection(…, right_leg, ankle_dims[1], "bottom","top", 0,
                           motor_bindings[3], poly_kwargs=sample_fd(KFD[3]))
else: left_ankle, right_ankle = left_leg, right_leg

# --- extra legs
rng, k = split(rng)
how_many_legs = randint(k, (), num_random_legs_min, num_random_legs_max + 1)   # default always 1
ankle_factor  = 2 if add_ankles else 0
max_num_legs  = min(P - SF - 3 - ankle_factor, J - 2 - ankle_factor)
rng, k = split(rng)
for key, mask in zip(split(k, max_num_legs), arange(max_num_legs) < how_many_legs):
    carry = maybe_add_leg(carry, (key, mask))            # Python loop, evaluation order matters

maybe_add_leg(carry=(state, body, prev_left, prev_right), (rng, mask)):
    _unused, k_choose, k_sub = split(rng, 3)
    if (uniform(k_choose) < 1.0) and mask:               # add_probability is hard-coded 1.0
        k_parent, k_leg, k_motor, k_poly = split(k_sub, 4)
        which  = randint(k_parent, (), 0, 2)             # 0=body, 1=prev_left, 2=prev_right
        parent = switch(which, [body, prev_left, prev_right])
        state, new = add_poly_connection(state, static, parent, get_leg_dims_fn(k_leg),
                        "bottom", "top", 0,
                        motor_binding=randint(k_motor, (), 0, MB-1),
                        joint_kwargs={motor_power: 3.0}, poly_kwargs=sample_fd(k_poly))
        update whichever of {body, prev_left, prev_right} == `which` to `new`

state = fix_out_of_bounds(state, body, static)

rng, k_goal, k_colour, k_fd, k_perm = split(rng, 5)
state = add_goal(k_goal, state, static, env_params, maybe_swap_position,
                 no_randomness=fix_goal_position)
state = randomise_floor_colour(k_colour, state, ued_params)
state.polygon.friction[0] = sample_friction_density_kwargs(k_fd)["friction"]   # FLOOR ONLY
return do_permute_state ? permute_state(k_perm, state, static) : state
```

Supporting functions (all in the same file):

* `add_rectangle_to_scene` / `add_circle_to_scene` / `add_revolute_joint_to_scene` /
  `add_fixed_joint_to_scene` are the `jax2d.scene` builders: they write into the first free slot,
  set `n_vertices=4` + centroid-relative vertices (rect), `radius` (circle), `inverse_mass =
  fixated ? 0 : 1/(area·density)`, `inverse_inertia` likewise, and **recompute the collision
  matrix** for joints. `add_circle_to_scene` returns `(circle_index, circle_index + P)`; the goal is
  created `fixated=True` so it has `inverse_mass = inverse_inertia = 0`.
* `add_poly_connection(state, static, parent, child_dims, parent_offset, child_offset,
  offset_gap=0.05, add_joint=True, motor_binding=0, relative_rotation=0.0, poly_kwargs={},
  joint_kwargs={}, add_fixed_joint=False)`: computes
  `a_dims = parent.vertices[1] * 2` (= (w, h) of the parent),
  `a_offset = parent.position + R(parent.rotation) @ δ(parent_offset, a_dims)` where
  `δ("left") = (gap - w/2, 0)`, `δ("right") = (-gap + w/2, 0)`, `δ("top") = (0, -gap + h/2)`,
  `δ("bottom") = (0, gap - h/2)`; `b_center = a_offset + R(rotation) @ (-δ(child_offset,
  child_dims))` with `rotation = parent.rotation + relative_rotation`. Then a rectangle is added and
  a joint from `parent.global_index` to the new index with
  `a_relative_pos = R(parent.rotation)⁻¹ (a_offset - parent.position)`,
  `b_relative_pos = R(rotation)⁻¹ (a_offset - b_center)`. Revolute joints get
  `motor_on=True, has_joint_limits=True, min_rotation=-π/4, max_rotation=π/4` and
  `motor_bindings[joint] = motor_binding`; fixed joints drop `motor_power` from `joint_kwargs`.
  Returns `(state, AugmentedRigidbody)` — a `RigidBody` copy plus `global_index`.
* `fix_out_of_bounds(state, body, static)`: takes the bbox of the dynamic polygons
  (slots `≥ SF`; inactive slots are replaced by `body`'s vertices+position), computes
  `to_right = max(0, 0.2 - min_x)`, `to_left = max(0, max_x - (5 - 0.2))`,
  `dx = to_right - to_left`, `dy = max(0, (0.4+0.1) - min_y)`; shifts **all** polygons with
  index `≥ SF` and **all** joints' `global_position` by `(dx, dy)`. (Circles are not considered in
  the bbox and the goal is added afterwards, so they are unaffected.)
* `_compute_initial_goal_position`: `x = (4.5-2.0)*U + 2.0` (or `*0.5 + 2.0 = 3.25` when
  `no_randomness`), `y = 1.0`; then `maybe_swap_position`.
* `add_goal`: adds a fixated circle at that position, radius `0.3`, and sets
  `circle_shape_roles[circle_idx] = 2` (blue).
* `randomise_floor_colour`: `polygon_shape_roles[0] = choice(k, 0..3, p=[floor probs])`.
* `sample_uniform(k, lo, hi, lo_ex, hi_ex)`: if no exclusion → `uniform(k, shape(lo), lo, hi)`;
  otherwise draw `r = uniform(k, shape(total), 0, total)` with `total = (lo_ex-lo) + (hi-hi_ex)` and
  map back into `[lo, lo_ex) ∪ (hi_ex, hi]`.

Structural budget for the `locomotion` preset (`P=10, C=2, J=6, T=1, SF=4, add_ankles=True`):
polygons = 4 fixtures + 1 torso + 2 legs + 2 ankles = 9, plus up to
`max_num_legs = min(P-SF-3-2, J-2-2) = min(1, 2) = 1` extra leg ⇒ 9–10 of 10 polygons;
joints = 2 (legs) + 2 (ankles) + at most 1 ⇒ 4–5 of 6; circles = the goal only (1 of 2);
thrusters = none (0 of 1). With `add_ankles=False` the budget becomes
`min(P-SF-3, J-2)` extra legs and 2 fewer polygons/joints.

---

## 4. Evaluation metrics

### 4.1 Episode / reward semantics (what is being measured)

Details of the transition are in spec 02; this section fixes exactly what a metric number means.

**Per physics substep** (`KinetixEnv.compute_reward_info`), with
`rs = polygon_shape_roles * polygon.active`, `cs = circle_shape_roles * circle.active` and the pair
lists from `get_pairwise_interaction_indices` (all rr pairs except fixture–fixture, all cr pairs,
all cc pairs):

```
reward = Σ_pairs [ role_i·role_j == 2 ] · manifold_active            # "goal reached"
lava   = Σ_pairs [ role_i·role_j == 3 ] · manifold_active            # "touched lava"
dist   = Σ_pairs [ role_i·role_j == 2 ] · ‖pos_i − pos_j‖            # only green↔blue pairs
reward = lava > 0 ? −1 : (reward > 0 ? +1 : 0)
info   = { "GoalR": reward > 0, "distance": dist }
```

`role_i·role_j == 2` ⇔ the pair is role 1 × role 2 (green/agent vs blue/goal); `== 3` ⇔
role 1 × role 3 (agent vs lava). Roles 0 (scenery) never contribute.

**Per `env.step`** (`engine_step`, `frame_skip = 2` substeps, `S = frame_skip`):

```
for k in 0..S-1: (state, (r_k, done_k = (r_k != 0), info_k))
timestep += 1
reward = any(done_k) ? r_{argmax(done_k)} : Σ_k r_k
done   = any(done_k) ∨ any(NaN in state) ∨ (timestep ≥ env_params.max_timesteps)
info   = any(done_k) ? info_{argmax(done_k)} : info_{S-1}
# dense shaping
Δd     = −(info["distance"] − last_distance) · dense_reward_scale      (NaN/±inf → 0)
reward = reward + ((last_distance == −1) ∨ dense_reward_scale == 0 ? 0 : Δd)
last_distance = done ? −1 : info["distance"]
```

So an episode terminates as soon as the goal is touched (+1) or lava is touched (−1), and is
otherwise cut off at `max_timesteps = 256` agent steps. With `dense_reward_scale = 0.2` the
per-step reward is in `[−1, 1]` plus a shaping term, so the episode return is roughly within
`[−256, 256]` (the shaping term can push it slightly outside).

**Per wrapper step** (`LogWrapper`), all fields of `LogEnvState`:

```
episode_returns  = (prev.episode_returns  + reward) * (1 − done)
episode_lengths  = (prev.episode_lengths + 1)      * (1 − done)
returned_episode_returns  = prev.returned_episode_returns  * (1−done) + new_episode_return * done
returned_episode_lengths  = prev.returned_episode_lengths  * (1−done) + new_episode_length * done
timestep = prev.timestep + 1
info["returned_episode_returns"] = prev.returned_episode_returns     # NOTE: pre-update value
info["returned_episode_lengths"] = prev.returned_episode_lengths     # NOTE: pre-update value
info["returned_episode_solved"]  = info["GoalR"]                     # this step's GoalR
info["timestep"]                 = prev.timestep
info["returned_episode"]         = done
```

The `returned_episode_*` values as seen *at the done step* are therefore the **previous** episode's
totals; the training logs must (and do) mask them with `done` and accept the one-episode lag, or
use the `evaluate_rnn` per-episode reconstruction (§4.2), which does not have this quirk.

### 4.2 Rollout used by every eval path — `evaluate_rnn` / `general_eval`

`kinetix/util/learning.py`. With `A = eval_num_attempts`, `L = number_of_levels`,
`S = env_params.max_timesteps = 256`:

```
init_obs, init_state = vmap(env.reset)(split(rng_reset, L), env_params, levels)    # per level
hstate = GeneralActorCriticRNN.initialize_carry(L)
mask   = ones(L, bool)                       # "episode still running"
length = zeros(L, int32)
for t in 0..S-1:
    rng, rng_action, rng_step = split(rng, 3)
    obs_in = observation_preprocessing_fn(obs) if given
    hstate, pi, _ = train_state.apply_fn(params, hstate, (obs_in, done))
    action = temperature == 1 ? pi.sample(rng_action) : pi._sample_n(rng_action, 1, temperature)
    obs, state, reward, done, info = vmap(env.step)(split(rng_step, L), state, action,
                                                   env_params, init_state)   # auto-reset to init_state
    next_mask = mask & ~done
    length   += mask                        # counts only the first episode
    mask      = next_mask
    record (state_t, reward_t, done_t, info_t)
done_idx = argmax(dones, axis=0)            # first done per level
```

Shapes: `states (S, L, …)`, `rewards (S, L)`, `dones (S, L)`, `infos` a dict of `(S, L)` arrays,
`done_idx (L,)`, `episode_lengths = length (L,)` = `min(first-done step + 1, S)`.

`general_eval` adds the return:

```
mask_ret     = arange(S)[:, None] < episode_lengths          # (S, L)
cum_rewards  = (rewards * mask_ret).sum(axis=0)              # (L,), undiscounted, first episode only
return (states, cum_rewards, done_idx, episode_lengths, infos)
```

Because the env auto-resets to `init_state` on `done`, `states` after termination are a *fresh*
episode; the mask keeps them out of the return and the solve rate.

### 4.3 `make_eval_fn` — the reduction to per-level metrics

`kinetix/util/eval_utils.py`. `make_eval_fn(eval_env, env_params, num_eval_attempts,
observation_preprocessing_fn=None, fixed_video_rng=None, temperature=1.0)`. It must be rebuilt on every
eval call when `observation_preprocessing_fn` closes over mutable state (RMS statistics).

```
for eval_name, spec in eval_specs:                    # ordered dict; order only affects RNG use
    rng, _rng, _video_rng = split(rng, 3)
    (states, returns, done_idxs, lengths, infos) =
        vmap(single_eval_step, (0, None, None))(split(_rng, A), train_state, spec)
        # single_eval_step = general_eval(rng, eval_env, env_params, train_state,
        #     spec.levels_to_eval_on, env_params.max_timesteps, spec.number_of_levels,
        #     keep_states=spec.plot_videos, return_trajectories=False, …)

    episode_dones = infos["returned_episode"]                       # (A, S, L)
    first_ep_mask = arange(S)[None, :, None] < lengths[:, None, :]  # (A, S, L)

    solved      = infos["returned_episode_solved"]                  # (A, S, L)
    solve_rate  = (solved * episode_dones * first_ep_mask).sum(axis=1)          # (A, L)
                  / maximum(1, (episode_dones * first_ep_mask).sum(axis=1))

    EpisodeMetrics(
        episode_returns            = returns.mean(axis=0),          # (L,)
        episode_lengths            = lengths.mean(axis=0),          # (L,)
        episode_solve_rates        = solve_rate.mean(axis=0),       # (L,)
        episode_solve_rates_best_of_k = (solve_rate > 0).any(axis=0).mean())   # scalar
```

Definitions to implement literally:

* **`episode_return[l]`** = mean over the `A` attempts of the undiscounted return of the first
  episode on level `l`.
* **`episode_length[l]`** = mean over attempts of the first episode's length (steps until done,
  capped at `S`; `length == S` ⇔ timeout).
* **`episode_solve_rate[l]`** = mean over attempts of the indicator
  "the step at which the first episode terminated had `GoalR == True`". A timeout yields `0`
  (denominator `max(1, 0)`). Because `episode_dones` is `True` only at the terminating step,
  the ratio is exactly `#solved_attempts / A` (per-level, in `{0, 1/A, …, 1}`).
* **`best_of_k`** = fraction of levels solved in **at least one** of the `A` attempts, i.e.
  `mean_l [ ∃a : solve_rate[a,l] > 0 ]`. Note `A` plays the role of `k`; there is no separate
  `k` config.

Video path (only when `spec.plot_videos`): use attempt `0`; if `num_envs_to_video > 0` keep
`indexes = permutation(video_rng, L)[:num_envs_to_video]` (with `fixed_video_rng = PRNGKey(102)` in
ppo/sfl/offline_bc so the same levels are filmed), else all levels; `states_to_plot = states[0][:, indexes]`
(shaped `(S, n, …)`); `RenderMetrics(states_to_plot, EpisodeMetrics(lengths[0][idx], returns[0][idx],
solve_rate[0][idx]), original_level_list_index=indexes)`.

`make_video_fn(env_params, static_env_params, render_fn)` turns `RenderMetrics` into frames
`vmap(vmap(render_fn))(states_to_plot)` → `(S, n, H, W, 3)` in `[0,1]`; if videos are not being
logged, `make_fake_video` allocates zeros with the same shapes so that `lax.cond` type-checks.

### 4.4 Logged metric names

`create_eval_metrics_dict_for_logging(eval_specs, eval_metrics, videos)`:

| key | value |
|---|---|
| `eval/{name}_episode_return` | `mean_l(EpisodeMetrics.episode_returns)` |
| `eval/{name}_episode_length` | `mean_l(episode_lengths)` |
| `eval/{name}_episode_solve_rate` | `mean_l(episode_solve_rates)` |
| `eval/{name}_episode_best_of_k_solve_rate` | `episode_solve_rates_best_of_k` (skipped if `== −1.0`, i.e. when the metric was built by `EpisodeMetrics.create_empty`) |
| `eval_avg/{name}_episode_return_{level}` | per-level return — **only when `name == "hand_designed"`** |
| `eval_avg/{name}_episode_solve_rate_{level}` | per-level solve rate (same condition) |
| `eval_avg/{name}_episode_length_{level}` | per-level length (same condition) |
| `media/eval_video_{level}` | `wandb.Video` (fps 15, gif) with caption `R = {ret:.2f} \| L = {len} \| S = {solve>0}` |
| `eval_video/{name}_episode_return_{level}` | video level's return |
| `eval_video/{name}_episode_length_{level}` | video level's length |
| `eval_video/{name}_episode_solve_rate_{level}` | video level's solve rate |

Frame transposition for the video: `np.asarray(frames).transpose(0, 3, 2, 1)[:, :, ::-1, :]`,
`(×255).astype(uint8)`.

Eval-spec names in the experiments (`EvalSpec(levels_to_eval_on, number_of_levels, level_names,
plot_videos, num_envs_to_video)`):

| experiment | specs |
|---|---|
| `experiments/ppo.py` | `hand_designed` (config eval levels, videos, all levels), `sampled` (512 levels sampled from `random` with `PRNGKey(100)`, names `DR/000…DR/511`, videos for 10) |
| `experiments/sfl.py` | `hand_designed`, `sampled` (512, no videos), optional `train_buffer` (`train_buffer_size` levels from the buffer), plus a separate `top_learnable` eval (5 best learnability instances) |
| `experiments/offline_bc.py` | `hand_designed`, `sampled` (512), optional `sampled_s`/`sampled_m` (512 s/m levels expanded to the `l` capacity, names `sml/{size}/NNN`), plus alias `sampled_l` |
| `experiments/plr.py` | no `EvalSpec`; a bespoke `_get_eval` over `hand_designed` and (if `EVAL_ON_SAMPLED`) 200 sampled levels |

Extra, experiment-specific metrics:

* `experiments/ppo.py` (training rollouts, from `traj_batch.info`): `episode_return`,
  `episode_solved`, `episode_length`, `num_completed_episodes`, each
  `Σ(info·done)/max(1, Σ done)`; plus `timing/num_updates`, `timing/num_model_forward_passes`,
  `timing/num_model_backward_passes`, `timing/num_env_steps`, `timing/sps`, `timing/sps_agg`, the
  loss dict (`loss/value`, `loss/entropy`, `loss/actor`, `loss/total`,
  `metrics/entropy_disentangled`, `metrics/g_squared`, `metrics/s`, `metrics/grad_norm`,
  `metrics/gns = s / g_squared`, `metrics/param_norm`).
* `experiments/sfl.py`: `eval_info/aggregate_return_{group}` and
  `eval_info/aggregate_solve_rate_{group}` where `group ∈ get_eval_level_groups(...)`
  (`s_all`, `s_handmade`, `l_mjc`, …); `learnability/collection/{learnability_selected,
  solve_rate_selected, learnability_sampled, solve_rate_sampled}_{mean,median,min,max}`;
  `learnability/update_over_time/{old,new,diff}_learnability`,
  `learnability/update_over_time/{old,new,diff}_episodes`; timing keys.
* `experiments/plr.py`: `eval/mean_eval_return`, `eval/mean_eval_learnability`,
  `eval/mean_eval_solve_rate`, `eval/mean_eval_eplen`; per level
  `eval_avg_return/{level}`, `eval_avg_learnability/{level}`, `eval_avg_solve_rate/{level}`,
  `eval_avg_episode_length/{level}`, `eval_get_max_eplen/{level}`,
  `episode_return_bigger_than_negative/{level}`; per group
  `eval_aggregate/return_{group}`, `eval_aggregate/solve_rate_{group}`; with `EVAL_ON_SAMPLED`
  also `eval/mean_eval_return_sampled`, `eval/mean_eval_solve_rate_sampled`,
  `eval/mean_eval_eplen_sampled`.

### 4.5 Secondary metrics and their formulas

**Learnability** (`experiments/sfl.py`):

```python
def compute_learnability(successes, total_episodes, do_correction=False):
    success_p = successes / jnp.maximum(1, total_episodes)
    learn = success_p * (1 - success_p)
    correction = total_episodes / (total_episodes + 1)
    if do_correction:
        learn = learn * correction
    return learn
```

i.e. `learn = p(1−p)`, optionally multiplied by `n/(n+1)`. `0` at `p ∈ {0,1}`, maximum `0.25` at
`p = 0.5`. `experiments/plr.py` computes the same thing from a rollout: episodes are delimited by
`done` indices (`argwhere(dones, size=50, fill_value=max_steps)`); per episode segment
`(start, end]` `success = Σ GoalR·mask`, `p = success.mean(where=valid)`, and the per-level score is
`(p(1−p)).sum(axis=agent)`.

**PLR-only derived metrics** (all per level, then averaged for the `eval/mean_eval_*` variants):

```
eval_returns  = cum_rewards.mean(axis=attempt)                       # mean return over attempts
eval_solves   = mean_attempt[ Σ_t solved·done·mask_t / max(1, Σ_t done·mask_t) ]
eval_learn    = mean_episodes[ p(1−p) ]                              # see above (holdout set)
eval_ep_lengths = episode_lengths.mean(axis=attempt)
eval_get_max_eplen = mean_attempt[ episode_lengths == max_timesteps ] # timeout rate
episode_return_bigger_than_negative = mean_attempt[ cum_rewards > −0.4 ]
```

`−0.4` is a heuristic "not obviously failing" threshold (a return of `−1` is one lava touch).

**Group aggregation**: for each group name from `get_eval_level_groups`, the **unweighted mean of
the per-level values** of that group (so `s_all` is the mean over the 10 `s` levels of a 74-level
eval, not a weighted average over episodes).

**Observation normalisation** (affects what the policy sees during eval, hence the metrics, but is
not a metric itself): when `config["rms_norm"]` is on, `observation_preprocessing_fn` =
`rms_normalise(rms, obs, flatten="auto")` applied *before* the network, and the running statistics
are updated during training via `parallel_rms_update` (`kinetix/util/learning_utils.py`), a
parallel/Chan-combined Welford update:

```
per leaf: n_b = Σ_dev count_local, Σx = Σ_dev sum, Σx² = Σ_dev sumsq     (jax.lax.psum)
          batch_mean = Σx / n_b ; batch_m2 = max(0, Σx² − n_b·batch_mean²)
          n_ab = n_a + n_b ; Δ = batch_mean − mean_a
          mean_ab = (n_a == 0) ? batch_mean : mean_a + Δ·(n_b/n_ab)
          var_ab  = (n_a == 0) ? batch_m2/n_b : (var_a·n_a + batch_m2 + Δ²·n_a·n_b/n_ab)/n_ab
```

**Gradient-noise-scale** (`kinetix/util/train_utils.py`), logged as `metrics/g_squared`,
`metrics/s`, `metrics/gns = s / g_squared`, `metrics/grad_norm`:

```
b_small = per-device batch, b_big = per_device_batch · num_devices
g²_local = Σ‖g_local‖²                          (sum over leaves)
G        = pmean(g) ;  ‖G‖² = Σ‖G‖²
g_squared = 1/(b_big − b_small) · (b_big·‖G‖² − b_small·g²_local)
s         = 1/(1/b_small − 1/b_big) · (g²_local − ‖G‖²)
gns       = s / g_squared
```

plus `EMA.update_ema` (unnormalised EMA, `beta = 0.97`):

```
new_count = count·β + 1
new_val   = (1/new_count)·value + (β·count/new_count)·prev
```

and `weight_norm(tree) = sqrt(Σ_leaves <x,x>)`.

**Checkpoints** (`kinetix/util/saving.py`, non-level parts): `save_params` writes
`bz2(pickle(dict))` as `params.pbz2`; `save_model` writes
`{"step", "params", "opt_state", "extra"}` to `full_model.pbz2` (skipped unless
`step ∈ {2048, 10240, 40960, 81920}` or final when `economical_saving` is on);
`save_pretrained_checkpoint` writes `params.safetensors` + `config.json` (config must contain a
`"model"` key). These affect reproducibility of evaluations, not the metric definitions.

### 4.6 What the eval evaluator does *not* define

There is **no** per-level normalised return, no optimal/baseline reference return, no regret, no
performance-optimality (utility/score) metric, and no interpolation/transfer metric anywhere in
this codebase. Concretely:

* returns are raw undiscounted episode returns (with dense shaping as per the env config);
* "solved" is the binary `GoalR` at the terminating step; the only aggregation over attempts is
  the mean (solve rate) and the any-attempt indicator (best-of-k);
* the only cross-level normalisation is the *grouping* mechanism (`{size}_all`,
  `{size}_{family}`) which averages raw per-level values;
* PLR/SFL "score"/"learnability" are *training-curriculum* signals (defined on rollout batches),
  not evaluation metrics of the final policy.

If a downstream comparison needs "performance optimality" or "regret" (as in some UED papers), it
must be defined outside Kinetix — the closest quantities available here are per-level
`episode_return`, `episode_solve_rate`, and `eval_get_max_eplen` (timeout rate).

---

## 5. Implementation checklist / gotchas for the OCaml port

Format

1. JSON arrays are index-keyed objects (`{"0":…}`), recursively; parse scalars as f64 and cast to
   f32 on load. Accept plain JSON arrays too.
2. Capacity comes from the file's own `static_env_params`; all four arrays must have exactly that
   length. Do not compact padding.
3. `env_params`/`static_env_params` must match the dataclass field sets exactly (missing or extra
   field = hard error in the reference implementation).
4. On load: ignore stored `collision_matrix` (recompute from joints), ignore `highlighted`,
   force `screen_dim = (500,500)` and `downscale = 4`, force `max_timesteps = 256`, zero the
   manifolds, leave `motor_auto = false`, `timestep = 0`, `last_distance = -1`.
5. `polygon.radius`, `circle.n_vertices`, `circle.vertices` are *junk* in real data — preserve,
   never interpret.
6. `expand_env_state` appends dummies at the end of the polygon array and shifts every unified
   index `≥ num_rects` by `added_rects`; dummies have `density = 0`, `active = false`.
7. `permute_state` keeps the first `SF` polygons in place, permutes the rest, permutes circles,
   joints, thrusters, remaps unified indices through `argsort(concat(perm_p, perm_c + P))`, and
   finally recomputes the collision matrix.

Generators

8. Path-critical RNG plumbing: `rng, _rng = split(rng)` then `split(_rng, n)` — the *number* of
   subkeys and their *order* are part of the distribution. A single extra or reordered draw changes
   every subsequent level.
9. Port `uniform`, `randint`, `choice` (with and without `p`, with `replace=False`),
   `permutation`, `split`, `fold_in` bit-exactly, and pin the JAX version.
10. `jax.random.choice` **does not require** `p` to sum to 1 (`r = cumsum(p)[-1]·(1−U)`), so the
    un-normalised weight vectors in `make_mutate_env` and `get_role` are intentional.
11. `argmin(active)` = lowest free slot; `argmin(score)` for proposal selection = first minimum on
    ties. Both are load-bearing for determinism.
12. Mutators are `lax.cond` no-ops on failed preconditions: the RNG is consumed either way, and
    nothing else happens (no partial write).
13. `mutate_add_connected_shape` returns `(state, valid)`; `valid` only biases proposal selection —
    it never undoes the mutation.
14. `recalculate_mass_and_inertia` is the invariant-keeper for fixated bodies
    (`inverse_mass == 0` ⇒ untouched, and no re-centring); `calculate_collision_matrix` is the only
    writer of `collision_matrix`.
15. The locomotion generator is *not* mutation based: it is a fixed construction order with
    `jax2d.scene` builders, and the joint anchor arithmetic in `add_poly_connection` must be
    reproduced exactly (including `a_dims = parent.vertices[1]*2` and the sign conventions of
    `_get_offset`).
16. `create_random_starting_distribution` and `test_ued` are broken in this snapshot (wrong arity
    for `create_empty_env`); do not port them as-is.

Metrics

17. Returns are sums of `frame_skip`-collapsed rewards over the **first** episode only, computed
    from the recorded `(reward, done, info)` stream — not from `LogEnvState` (whose
    `returned_episode_returns` is one episode stale).
18. Solve rate = mean over attempts of "the terminating step had `GoalR`", masked by
    `t < episode_length`; timeout ⇒ `0`. Best-of-k = fraction of levels solved at least once.
19. Video level selection uses `permutation(PRNGKey(102))` in ppo/sfl/offline_bc; curriculum
    evaluation sets use `PRNGKey(100)`.
20. All level-set metrics are means over levels, then over attempts (in that nesting); group
    aggregates are unweighted means over the group's levels.

---

## 6. Open questions / risks

* **JAX version drift.** `pyproject.toml` allows `jax>=0.4.37,<=0.9.0`. `jax.random.permutation`'s
  algorithm (and the `independent=` keyword) changed inside that range, and `randint`'s
  rejection/`span` handling is version-sensitive. Bit-identical sampling therefore requires pinning
  one version; document the choice next to the port.
* **Two writers.** `export_env_state_to_json` writes `collision_matrix`, `gravity` and manifold
  entries via `to_state_dict(list)`, i.e. index-keyed objects, consistent with the shipped files —
  but it writes `active`/`highlighted` as JSON booleans and `screen_dim` as an index object, so a
  round-trip is byte-compatible only if the OCaml writer reproduces that exact encoding.
* **`expand_env_state` index remapping assumes the input polygon array is dense up to
  `num_rects`.** Levels produced by `mutate_remove_shape` can have holes *before* appended dummies;
  the remap (`idx >= num_rects ⇒ +added_rects`) is still correct there because circles always live
  above all polygons, but any future re-ordering of the unified index space would silently corrupt
  joints.
* **`env_params` in files vs configs** (`dense_reward_scale` 0.1 vs 0.2) is a live inconsistency;
  the spec treats config values as authoritative for evaluation.
* **`configs/eval/eval_general.yaml`** references `easy.simple_thruster`, which does not exist in
  `kinetix/levels`, so that preset cannot be loaded.
* The `l` set is only 40 of the paper's levels; the directory is authoritative, not the paper.
