# Jax2D v1.0.2 — Implementation Specification (for an OCaml/Nx port)

> **Provenance.** Derived by reading the reference sources
> ([FLAIROx/Kinetix](https://github.com/FlairOx/Kinetix),
> [MichaelTMatthews/Jax2D](https://github.com/MichaelTMatthews/Jax2D), both
> MIT licensed); code excerpts are the reference's, quoted to pin a semantic.
> Jax2D is the engine Kinetix embeds; the note describes it as it behaves when
> called from Kinetix. This note is the specification this port is written
> against — see `doc/plan.md` §4.

Source of truth: Jax2D at tag v1.0.2, as vendored by Kinetix.

| file | lines | role |
|---|---|---|
| `sim_state.py` | 218 | all dataclasses + the two parameter structs (constants live here) |
| `maths.py` | 21 | `rmat`, `sv_cross`, `vs_cross`, `zero_to_one` |
| `collision.py` | 580 | manifold generation (3 algorithms) + per-contact impulse resolution |
| `joint.py` | 181 | joint warm start, joint solve, motor |
| `engine.py` | 1164 | world layout, mass properties, pair enumeration, collision matrix, solver driver, `step`, `create_empty_sim` |
| `scene.py` | 359 | authoring helpers (`add_*_to_scene`) |

Everything is `float32` unless stated otherwise (JAX default `jax_enable_x64=False`). Indices are `int32`
(`create_empty_sim` uses `dtype=int`, which is `int32` when x64 is off), masks are `bool`. Every number below
must be reproduced in `float32`; there is no `float64` anywhere.

---

## 0. Conventions and primitive operations

Position/velocity/vertex fields are 2-vectors with component order `(x, y)`. Row-major `(N, 2)` arrays.

```python
# maths.py
def rmat(angle):                     # 2x2 rotation matrix
    c, s = cos(angle), sin(angle)
    return [[c, -s], [s, c]]

def sv_cross(x, v):  return [-x * v[1],  x * v[0]]    # scalar × vector  (x is the angular value)
def vs_cross(v, x):  return [ x * v[1], -x * v[0]]    # vector × scalar
def zero_to_one(x):  return select(x == 0, ones_like(x), x)
```

Definitions used throughout (let `cross(u, v) = u.x*v.y - u.y*v.x`):

* world transform of a local point `p`: `world = rmat(rotation) @ p + position` (rotation is radians, **not**
  wrapped to `[0,2π)`);
* velocity of a body point at world offset `r`: `v + sv_cross(ω, r) = v + (-ω*r.y, ω*r.x)`;
* `rot_left = rmat(π/2)`. **Do not simplify this to `[[0,-1],[1,0]]`**: with `float32`
  `cos(π/2) = -4.3711388e-08`, so `rot_left @ v = (-v.y + (-4.371e-8)*v.x, v.x + (-4.371e-8)*v.y)`.
  The reference implementation contains this epsilon and a bit-comparable port must too.
* All divisions by a possibly-zero scalar go through `zero_to_one` (denominator becomes `1.0` instead of `0`).
  This is load-bearing: NaNs would otherwise poison `argmin`/`argsort`/`min`/`max` downstream.
* Boolean masks are used directly as multipliers (`mask * float`, `mask * int`). In OCaml these must be
  cast explicitly (`if b then 1.0 else 0.0`). `jnp.maximum(float, bool)` promotes the bool to `1.0/0.0`.

Scalar cross helpers appear in three spellings in the source; they are all the same 2D cross:

| call | expansion |
|---|---|
| `jnp.cross(p, q)` (2-vectors) | `p.x*q.y - p.y*q.x` |
| `jnp.cross(v, w)` (2-vectors) | `v.x*w.y - v.y*w.x` |
| `sv_cross(w, r)` | `(-w*r.y, w*r.x)` |
| `vs_cross(n, 1.0)` | `(n.y, -n.x)` |

---

## 1. World layout

### 1.1 Fixed capacities (`StaticSimParams`, `sim_state.py:206-218`)

All fields are **static** (part of the compiled program shape), not runtime state.

| field | default | meaning |
|---|---|---|
| `num_polygons` | 12 | capacity of the polygon slot array (`P`) |
| `num_circles` | 12 | capacity of the circle slot array (`C`) |
| `num_joints` | 12 | capacity of the joint array (`J`) |
| `num_thrusters` | 12 | capacity of the thruster array (`T`) |
| `max_polygon_vertices` | 4 | `V`. **Must be 4**: the polygon–polygon path hardcodes 4 vertex reads, `calc_inverse_inertia_polygon` and `calc_inverse_mass_polygon` derive their triangle sets from `V` (2 triangles), and scene authoring pads to `V`. |
| `num_solver_iterations` | 10 | PGS sweeps per step |
| `solver_batch_size` | 16 | parallel lanes per collision batch |
| `do_warm_starting` | `True` | enables impulse warm starting + accumulator persistence |
| `num_static_fixated_polys` | 4 | `K`: polygons `0..K-1` are the pristine "level geometry" (floor/walls/ceiling): they get `collision_mode = 2`, and pairs *among them* are pruned from the pair list |

**Unified shape index space**: `[0, P)` = polygons, `[P, P+C)` = circles. Joints and thrusters store global
indices in this space. The collision matrix is index space of size `P + C`.

`select_shape(state, index, static)` gathers a single `RigidBody` from either container:

```python
polygon = tree_map(lambda x: x[index], state.polygon)
circle  = tree_map(lambda x: x[index - P], state.circle)
return tree_map(lambda r, c: lax.select(index < P, r, c), polygon, circle)
```

Consequences a port must honour:
* `index - P` is evaluated even for polygon indices ⇒ **negative indexing wraps** (JAX/Python semantics; in
  OCaml use `(idx mod C + C) mod C`, or better: guard by branching, since the value is discarded).
* out-of-range *positive* gathers (a polygon array read with a circle index) yield unspecified — in
  practice clamped — values; again the value is discarded by the `select`, so any deterministic garbage is
  fine, but the port must not trap.
* both containers must have **identical leaf shapes and dtypes** (`n_vertices` int32 in both, `vertices`
  `(V,2)`, `radius` float32 in both), otherwise the `select` is ill-typed.

### 1.2 `RigidBody` (shared by polygons and circles), `sim_state.py:7-66`

| field | shape / dtype | semantics |
|---|---|---|
| `position` | `(P,2)` / `(C,2)` f32 | world-space **centroid (centre of mass)** |
| `rotation` | `(P,)` / `(C,)` f32 | radians, unwrapped |
| `velocity` | `(N,2)` f32 | m/s of the centroid |
| `angular_velocity` | `(N,)` f32 | rad/s |
| `inverse_mass` | `(N,)` f32 | `1/m`; **`== 0.0` means infinite mass / static** (exact float compare) |
| `inverse_inertia` | `(N,)` f32 | `1/I` about the centroid; `== 0.0` means infinite inertia |
| `friction` | `(N,)` f32 | unitless coefficient, used as `friction * base_friction` |
| `restitution` | `(N,)` f32 | 0 = inelastic, 1 = "bouncy"; combined with **`min`** (see the §3 preamble) |
| `collision_mode` | `(N,)` int32 | `0` = inert (collides only with mode-`2` bodies); `1` = normal (collides with `1` and `2`); `2` = collides with everything (used for level geometry). Exactly: `should_collide(a,b) = (a.mode==2) \| (b.mode==2) \| (a.mode*b.mode > 0)` |
| `active` | `(N,)` bool | slot in use. Inactive slots are excluded from every manifold/joint/thruster computation and are the free-list (`argmin(active)`) for the `add_*` helpers |
| `n_vertices` | `(P,)` int32 (**also present, always 0, on circles**) | number of real vertices, `>= 3` for an active polygon; `3` or `4` in practice |
| `vertices` | `(P,V,2)` f32 (**zeros on circles**) | local-space vertices **clockwise, first vertex = top-left**; slots `>= n_vertices` are zero padding |
| `radius` | `(C,)` f32 (**zeros on polygons**) | circle radius |

Vertex ordering is load-bearing: for clockwise ordering the outward face normal of edge `i` is
`rot_left @ (v_{i+1} - v_i) / |v_{i+1} - v_i|` (see §3.3). `add_rectangle_to_scene` produces
`[(-w/2, h/2), (w/2, h/2), (w/2, -h/2), (-w/2, -h/2)]`, i.e. TL, TR, BR, BL.

`n_vertices` masking rules (must be replicated exactly):
* polygon inertia: triangle mask `i < n_vertices` over the 4 wrap edges (see §1.4 quirk);
* polygon mass triangulation: mask `i < n_vertices - 2` over 2 fan triangles;
* circle–polygon clipping: `dists[3]` is replaced by `max(dists[0:3]) + 1` when `n_vertices == 3`;
* SAT projections: when `n_vertices == 3`, the 4th projection is replaced by `min(proj[0:3]) - 1` (for the
  *reference* body) / `max(proj[0:3]) + 1` (for the *incident* body) so that it cannot win `min`/`max`.

### 1.3 `Joint`, `Thruster`, `CollisionManifold`, `SimState`

```
Joint (per slot, J slots)                                  Thruster (per slot, T slots)
  a_index            int32  (global shape index)             object_index     int32 (global shape index)
  b_index            int32                                   relative_position (2,) f32  (local, parent frame)
  a_relative_pos     (2,) f32 (local, parent frame)          rotation          f32 (local, radians)
  b_relative_pos     (2,) f32                                power             f32 (multiplier, 1.0 default)
  global_position    (2,) f32  (cache, see §4.4)             global_position   (2,) f32  (cache, see §5 / §7 step 11)
  active             bool                                    active            bool
  acc_impulse        (2,) f32   (see §6.4)
  acc_r_impulse      ()   f32   (see §6.4)
  motor_speed        f32  (multiplier of base_motor_speed)
  motor_power        f32  (multiplier of base_motor_power)
  motor_on           bool
  motor_has_joint_limits bool
  min_rotation       f32
  max_rotation       f32
  is_fixed_joint     bool
  rotation           f32  (reference relative rotation)

CollisionManifold (per manifold, NOT per pair)   arrays:
  normal                     (2,) f32             rr: (nrr,2,2)   cr/cc: (n,2)
  penetration                ()   f32             rr: (nrr,2)     cr/cc: (n,)
  collision_point            (2,) f32             rr: (nrr,2,2)   cr/cc: (n,2)
  active                     bool                 rr: (nrr,2)     cr/cc: (n,)    bool
  acc_impulse_normal         ()   f32             rr: (nrr,2)     cr/cc: (n,)
  acc_impulse_tangent        ()   f32             rr: (nrr,2)     cr/cc: (n,)
  restitution_velocity_target()   f32             rr: (nrr,2)     cr/cc: (n,)
                                                  (declared `jnp.ndarray`, always used as a scalar)

SimState
  polygon, circle: RigidBody        joint: Joint       thruster: Thruster
  collision_matrix: (P+C, P+C) bool
  acc_rr_manifolds: CollisionManifold(nrr)     # warm-start / accumulator storage
  acc_cr_manifolds: CollisionManifold(ncr)
  acc_cc_manifolds: CollisionManifold(ncc)
  gravity: (2,) f32                            # default [0.0, -9.81]
```

`restitution_velocity_target` holds `vn * min(restitution_a, restitution_b)` where `vn` is the **pre-impulse**
normal relative velocity measured at manifold-generation time (see the §3 preamble).

### 1.4 Mass / inertia derivation from geometry (`engine.py:96-213`)

Circles (`density` = ρ):

```
mass      = π r² ρ                    inverse_mass    = 1 / zero_to_one(mass)
I_polar   = π r⁴ ρ / 4                inverse_inertia = 1 / zero_to_one(I_polar)   # r⁴ = jnp.pow(r, 4)
```

Polygons — centroid:

```
n_tri  = V - 2                                  # V = 4 ⇒ 2 triangles
tri    = [(v0, v_{i+1}, v_{i+2}) for i in 0..n_tri-1]     # fan from vertex 0
area(a,b,c):
    width  = |b - a|
    t      = (b - a) / (width == 0 ? 1 : width)
    proj   = a + dot(c - a, t) * t
    height = |c - proj|
    return width * height / 2
mask_i = i < n_vertices - 2
sum_area = Σ mask_i * area_i
com   = Σ_i (i < n_vertices ? v_i : 0) / n_vertices          # arithmetic mean of the REAL vertices
inverse_mass = 1 / zero_to_one(sum_area * density)
```

Note `com` divides by `n_vertices` (not by the number of masked entries); padding vertices are zero so this
equals the plain mean of the real vertices. `com` is the offset that must be added to `position` and
subtracted from `vertices` so that the centroid sits at the origin.

Polygons — inertia (second moment about the centroid):

```
edges   = [(i, (i+1) % V) for i in 0..V-1]        # V=4 ⇒ (0,1),(1,2),(2,3),(3,0)
mask_i  = i < n_vertices
for each edge (i,j) with p1 = v_j, p2 = v_i:      # NOTE the swap: p1 is the SECOND vertex
    D     = cross(p1, p2)
    intx2 = p1.x² + p2.x*p1.x + p2.x²
    inty2 = p1.y² + p2.y*p1.y + p2.y²
    I     = | (0.25 * D / 3.0) * (intx2 + inty2) |
I_total = Σ mask_i * I_i * density
inverse_inertia = 1 / zero_to_one(I_total)
```

**Quirk to reproduce:** for a triangle (`n_vertices == 3`) `mask` keeps only `i = 0,1,2`, i.e. the edges
`(0,1)`, `(1,2)`, `(2,3)`; edge `(2,3)` uses the zero padding (contribution `0`) and the true closing edge
`(2,0)` — table index 3 — is masked out. The fan triangle `(0, v2, v0)` is therefore silently dropped, so a
triangle gets a slightly *too small* `I` (too large `inverse_inertia`). Do **not** "fix" this: it changes
trajectories.

Recomputation entry point (`recalculate_mass_and_inertia(state, static, poly_density, circle_density)`):

1. `(inv_m, com_delta) = vmap(calc_inverse_mass_polygon)(polygon.vertices, polygon.n_vertices, ·, ρ)`
2. `inv_m *= (polygon.inverse_mass != 0)` — the **pre-existing** value decides static-ness
3. `com_delta = where(pre-existing polygon.inverse_mass == 0, 0, com_delta)`
4. `polygon.position += com_delta`, `polygon.vertices -= com_delta` (broadcast over vertices)
5. `inv_I = vmap(calc_inverse_inertia_polygon)(new vertices, n_vertices, ·, ρ) * (pre-existing inverse_inertia != 0)`
6. `circle.inverse_mass    = calc_inverse_mass_circle(radius, ρ)    * (pre-existing circle.inverse_mass != 0)`
7. `circle.inverse_inertia = calc_inverse_inertia_circle(radius, ρ) * (pre-existing circle.inverse_mass != 0)`
   ← note: gated on **inverse_mass**, not inverse_inertia (copy the asymmetry).

### 1.5 Level construction: `create_empty_sim` and the `add_*_to_scene` helpers

`create_empty_sim(static, add_floor=True, add_walls_and_ceiling=True, scene_size=5, floor_offset=0.2)`
builds the pristine state used by Kinetix: all arrays zero, all `inverse_mass = inverse_inertia = 0`
(every slot is static until the authoring helpers set masses), `friction = 1.0`, `restitution = 0.0`,
`collision_mode = 1` with `.at[:K].set(2)`, `n_vertices = 4` for all polygons, `gravity = [0, -9.81]`,
`joints.global_position = 256` (sentinel), thruster `active = false`.

With `add_floor`, polygon 0 becomes a big static rectangle centred at `(scene_size/2, -scene_size+floor_offset)`
with local vertices `[(s/2, s+fo), (s/2, -s-fo), (-s/2, -s-fo), (-s/2, s+fo)]`; with
`add_walls_and_ceiling`, polygons 1..3 are the two half-plane walls and the ceiling (all `inverse_mass = 0`).
Half-spaces are *not* a special shape type: they are large static polygons. `active[0:4] = true`.

Derivation performed by authoring (`scene.py`):
* `add_polygon_to_scene`: pad `vertices` to `(V,2)` with zeros; `(inv_m, d) = calc_inverse_mass_polygon(...)`;
  `position += d`; `vertices -= d`; `inv_I = calc_inverse_inertia_polygon(...)`; then
  `inv_m *= !fixated`, `inv_I *= !fixated`; set the slot `active=true`; `n_vertices = n`.
  Global index returned = polygon slot (polygons occupy the low index range).
* `add_circle_to_scene`: `inv_m = 1/zero_to_one(π r² ρ)`, `inv_I = 1/zero_to_one(π r⁴ ρ/4)`, then
  `*= !fixated`; global index = `slot + P`.
* `add_revolute_joint_to_scene` sets `is_fixed_joint = False` and writes motor/limit fields; defaults
  `motor_speed = 1.0`, `motor_power = 1.0`, `has_joint_limits = False`, `min_rotation = -π`,
  `max_rotation = +π`. It then **recomputes the collision matrix**.
* `add_fixed_joint_to_scene` sets only `is_fixed_joint = True` (it does *not* touch `rotation`, motor or
  limit fields; callers such as Kinetix set `rotation` to the desired target relative rotation, e.g.
  `b.rotation - a.rotation`). It also recomputes the collision matrix.
* Adding to a full array is a no-op (`select(can_add, new, old)`); the slot is `argmin(active)`
  (first free slot).

---

## 2. Collision candidate pairs

There is **no broad phase and no pruning at runtime**: every pair in the fixed lists below is evaluated every
step. Pruning happens once, statically, in two places: (a) the pair lists, (b) the collision matrix (joint
filtering), plus the per-shape `active`/`collision_mode` masks at manifold-generation time.

### 2.1 Pair lists (`engine.py:613-663`), built once at `PhysicsEngine.__init__`

```
nrr_all = P*(P-1)/2            = 66   (P=12)
nrr_sf  = K*(K-1)/2            =  6   (K=4)
nrr     = nrr_all - nrr_sf     = 60
ncr     = C*P                  = 144  (C=12)   # circle-major!
ncc     = round(C*(C-1)/2)     = 66
```

`poly_poly_pairs : (nrr, 2) int32` — enumerate `for r1 in 0..P-1: for r2 in 0..P-1:` and keep every entry with

```
r1 < r2  AND  NOT (r1 < K AND r2 < K)
```

appended in enumeration order, i.e. lexicographic in `(r1, r2)` with every pair entirely inside `[0, K)`
removed. With `P = 12, K = 4` the list is exactly
`(0,4)…(0,11), (1,4)…(1,11), (2,4)…(2,11), (3,4)…(3,11), (4,5)…(4,11), …, (10,11)` — 32 + 28 = 60 entries
(the 6 dropped ones are `(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)`). Entries are `(a, b)` with `a = r1 < b = r2`.

`circle_poly_pairs : (ncr, 2) int32` — `for c in 0..C-1: for r in 0..P-1:` append `(c, r)`. Entry `i = c*P + r`.
**The first element is the local circle slot index, not a global index**; the global index used for the
collision matrix is `c + P`.

`circle_circle_pairs : (ncc, 2) int32` — `for c1 in 0..C-1: for c2 in 0..C-1:` append `(c1, c2)` iff
`c1 < c2`, lexicographic. (The reference code writes "no-op" entries at the next free slot for invalid
combinations and drops out-of-range writes; a straightforward filtered comprehension produces the same list.)

Pair counts per group can be zero (e.g. `C=1 ⇒ ncc=0`); zero-length tensors must be handled.

### 2.2 `should_collide` (mode filter, used at manifold generation)

```python
def should_collide(a, b):
    return ((a.collision_mode == 2) | (b.collision_mode == 2)) | (a.collision_mode * b.collision_mode > 0)
```

Truth table for `(mode_a, mode_b)`: `(1,1)=T (1,2)=T (2,2)=T (0,1)=F (0,0)=F (0,2)=T (2,0)=T`.

Note the multiplication is `int32`; `0*0>0` is false.

### 2.3 The collision matrix (joint filtering), `engine.py:215-252`

Static, recomputed whenever a joint is added. `S = P + C`.

```
M0 = NOT eye(S, bool)                    # all true except the diagonal (no self-collision)
for j in (tile(arange(J), J)):           # J*J = 144 iterations, joint slots cycled 0..J-1, J times
    row = M[j.a_index, :] & M[j.b_index, :]          # both length S
    col = M[:, j.b_index] & M[:, j.a_index]
    cand = row & col
    new  = M
    new[j.a_index, :] = cand
    new[:, j.b_index] = cand
    new[j.b_index, :] = cand
    new[:, j.a_index] = cand
    M = j.active ? new : M               # lax.select over the whole matrix
```

Ordering inside one joint's update matters (the four writes go through a single functional `.at` chain, so
later writes win where they overlap, e.g. element `[a][a]` gets `cand[a]` from the column write).
The scan runs the *same* joint `J` times cyclically; the matrix is **not** symmetrised in general (after a
chain of joints, `M[i][j]` and `M[j][i]` can disagree). Only these entries are ever read:

| group | lookup |
|---|---|
| poly–poly `(r1, r2)`, `r1 < r2` | `M[r1, r2]` |
| circle–poly `(c, r)` | `M[c + P, r]` |
| circle–circle `(c1, c2)` | `M[c1, c2]` |

The lookup is done inside the solver as

```python
does_collide = collision_matrix[
    s1_index + P * logical_not(shape1_poly),
    s2_index + P * logical_not(shape2_poly)]
```

with the static flags `shape1_poly`/`shape2_poly` per group (`rr: (T,T)`, `cr: (F,T)`, `cc: (F,F)`).

Effect: a jointed pair `(a,b)` yields `M[a,a] = false ⇒ cand[a] = false ⇒ M[a,b] = M[b,a] = false`, so
jointed bodies never collide; shapes whose collision sets are narrowed by the AND-of-rows also lose collisions
with other shapes over repeated application.

---

## 3. Manifold generation

Called once per step, for **all** pairs, right after gravity is applied and **before** motors, thrusters and
warm starting (§7). Signature of each generator: `(body_a, body_b, warm_start_manifold) -> manifold`, and each
zeroes the whole manifold when it is inactive.

The normal convention in `resolve_collision` is: **`normal` points from `a` toward `b`**; positive normal
impulse separates `b` along `+normal` and `a` along `-normal`.

Restitution target, computed in all three generators after the normal/contact point are known:

```python
vn    = dot(v_b + sv_cross(ω_b, cp - pos_b) - v_a - sv_cross(ω_a, cp - pos_a), normal)
v_rest = vn * min(a.restitution, b.restitution)      # min, NOT the product the docstring claims
```

`vn < 0` when approaching. `v_rest` is stored per manifold and re-used by every solver iteration.

Accumulator carry-over (all three generators, identical pattern):

```python
acc = ws_manifold.active & <this manifold's active> ? ws_manifold.acc : 0
penetration / normal / point / active / v_rest are always overwritten
finally: the whole manifold is `select(active, value, 0)`  # inactive ⇒ ALL fields zero, incl. accumulators
```

### 3.1 Circle–circle (`generate_manifold_circle_circle`, `collision.py:151-193`)

```
n           = b.position - a.position
dist        = |n|
r           = a.radius + b.radius
active      = (dist < r) & a.active & b.active & should_collide(a, b)
penetration = r - dist
normal      = n / zero_to_one(dist)              # (0,0) if the centres coincide (zero_to_one → dist 1)
collision_point = a.position + normal * a.radius # on A's surface
v_rest      = vn * min(a.restitution, b.restitution)
```

One manifold per pair; array index = the pair index.

### 3.2 Circle–polygon (`generate_manifold_circle_polygon`, `collision.py:196-282`)

Arguments are `(circle, polygon)`, so `a = circle`, `b = polygon`.

1. Work in polygon-local space: `M = rmat(polygon.rotation)`, `c_local = Mᵀ @ (circle.position - polygon.position)`.
2. Build the 4 edge endpoints: `next = concat(v[1:], v[:1])`, then `next[n_vertices-1] = v[0]`
   (for `n_vertices = 3`: `next = [v1, v2, v0, v0]`; the 4th edge is garbage and masked later).
3. For each of the 4 edges `(v_i, next_i)` — "closest point on segment", returning `(inside_halfplane, clipped, dist)`:

```
signed_dist = (b.x-a.x)*(p.y-a.y) - (b.y-a.y)*(p.x-a.x)       # = cross(b-a, p-a)
along = (b - a); along /= zero_to_one(|b - a|)                # normalised direction
dot   = dot(along, p - a)
dot_c = clip(dot, 0, |b - a|)                                 # NOTE: the norm is recomputed here
clipped = a + dot_c * along
inside_halfplane = signed_dist < 0                            # CW winding ⇒ inside is negative
dist = |clipped - p|
```

4. `closest_edge = argmin(dists)`, with `dists[3] = (n_vertices == 3) ? max(dists[0:3]) + 1 : dists[3]`.
5. `inside = in_a & in_b & in_c & (in_d | (n_vertices == 3))`, `closest = clips[closest_edge]`.
6. `u = c_local - closest` (from the polygon boundary toward the circle centre), `d = |u|`,
   `active = ((d <= r) | inside) & circle.active & polygon.active & should_collide(polygon, circle)`.
7. Normal:

```
normal_world = M @ u * (inside ? -1 : +1)
normal       = -normal_world / zero_to_one(|normal_world|)
```
i.e. outside case: `(closest - centre)/d` (points from the circle into the polygon); inside case:
`+ (centre - closest)/d`.
8. `collision_point = M @ closest + polygon.position` (on the polygon boundary);
   `penetration = inside ? r : r - d`.
9. `v_rest` as in §3 preamble with `(a, b) = (circle, polygon)`.

### 3.3 Polygon–polygon (`generate_manifolds_polygon_polygon`, `collision.py:284-471`)

Produces **two** manifolds per pair (stacked on axis 0), both sharing `normal` and `penetration`.

#### 3.3.1 SAT (`find_axis_of_least_penetration(a, b)`, `collision.py:483-580`)

Returns `(highest_separation, highest_sep_axis_index, highest_sep_incident_face)` where the incident face is
expressed in **b's world space**.

```
b_world[j]  = rmat(b.rotation) @ b.vertices[j] + b.position        for j in 0..3 (4 reads, always)
b_in_a[j]   = rmat(a.rotation)ᵀ @ (b_world[j] - a.position)
a_local[j]  = a.vertices[j]
a_normals[i]= rot_left @ (next_a[i] - a.vertices[i]) / zero_to_one(|next_a[i] - a.vertices[i]|)
```

`next_*` built exactly as in §3.2 (`concat(shift)`, then `next[n_vertices-1] = v[0]`).

```
highest_sep   = -99999.0        # float
highest_index = -1              # int
highest_inc   = [0, 0]          # int32
for i in 0..3:                                  # all four, always
    pa[j] = dot(a_normals[i], a_local[j])
    pb[j] = dot(a_normals[i], b_in_a[j])
    pa[3] = (a.n_vertices == 3) ? min(pa[0:3]) - 1 : pa[3]
    pb[3] = (b.n_vertices == 3) ? max(pb[0:3]) + 1 : pb[3]
    separation = min(pb) - max(pa)               # > 0 ⇒ separated along this axis
    inc        = argsort(pb)[0:2]                # the two b-vertices deepest into a's halfplane
    is_best    = (separation > highest_sep) & (i < a.n_vertices)
    highest_sep   = is_best ? separation : highest_sep
    highest_index = is_best ? i : highest_index
    highest_inc   = is_best ? inc : highest_inc
return (highest_sep, highest_index, [b_world[inc0], b_world[inc1]])
```

Details a port must reproduce: the `-99999.0` sentinel; `highest_index` may remain `-1` in degenerate cases
(zero-area or NaN polygons); `argsort` of 4 values with the masked 4th entry; ascending order (ties: stable,
so lower index first).

#### 3.3.2 Reference/incident face selection

```
(a_sep, a_idx, a_inc) = SAT(a, b)     # a's faces vs b's vertices; a_inc is a face of b
(b_sep, b_idx, b_inc) = SAT(b, a)     # b's faces vs a's vertices; b_inc is a face of a

eps             = 0.01                                   # "stop collision point flip-flopping"
a_has_most_pen  = a_sep + eps < b_sep                    # a is (slightly) more penetrated
most_sep        = max(a_sep, b_sep)
is_colliding    = (most_sep < 0) & a.active & b.active & should_collide(a, b)

a_face = [a_world[a_idx], a_world[(a_idx + 1) % a.n_vertices]]
b_face = [b_world[b_idx], b_world[(b_idx + 1) % b.n_vertices]]
ref_face      = a_has_most_pen ? b_face : a_face         # the face with the LARGER separation
incident_face = a_has_most_pen ? b_inc  : a_inc          # the other body's deepest edge
```

Penetration reported: `penetration = -most_sep` (the same value for both manifolds).

Normal: `normals[i] = rot_left @ (v_{i+1} - v_i) / |…|` are **outward** normals for CW winding, so

```
normal = a_has_most_pen ? -(rmat(b.rotation) @ b_normals[b_idx])
                        :  (rmat(a.rotation) @ a_normals[a_idx])
```

i.e. the outward normal of the reference face, negated when `b` is the reference face, so that `normal` always
points from `a` into `b`. (`normals` are computed from local vertices with the same `next_vertices` masking.)

#### 3.3.3 Reference space and clipping

Let `d = ref_face[0] - ref_face[1]`, `L = |d|`, `u = d / L`.

```
r1_angle = π + arctan2(d.x, d.y)          # NOTE the argument order (x first)
r1_M     = rmat(r1_angle)
```

Because `cos(π + atan2(d.x, d.y)) = -d.y/L` and `sin(π + atan2(d.x,d.y)) = -d.x/L`, applying `r1_M` to a
vector `v` is exactly:

```
ref_space(v) = ( cross(u, v), -dot(u, v) )
```

Properties (the port may implement either form, but the float32 rounding of `r1_M` differs slightly from the
closed form — prefer `rmat(r1_angle)` for bit-comparability):

* `ref_face[0] ↦ (0, 0)`, `ref_face[1] ↦ (0, L)` — the reference face is the segment `{0} × [0, L]`;
* `X = ref_space(v).x` is the **signed penetration depth** (X > 0 ⇒ `v` is on the inner side of the reference
  plane, X < 0 ⇒ outside/separated);  `Y` runs along the reference face.

```
inc_ref = [ref_space(incident_face[0] - ref_face[0]), ref_space(incident_face[1] - ref_face[0])]
clipped = clip(inc_ref, min = [-99999, 0], max = [999999, L])     # per-component
```

(The X bounds are effectively inert; the Y clamp performs the segment clipping.)

```
i1 = argmax(clipped[:,0])                        # the DEEPER incident vertex
cp1_ref = clipped[i1];            cp2_ref = clipped[1 - i1]
cp1 = r1_Mᵀ @ cp1_ref + ref_face[0]
cp2 = r1_Mᵀ @ cp2_ref + ref_face[0]
both_points_in_neg_space = min(clipped[:,0]) > 0  # both incident vertices are strictly penetrating
```

#### 3.3.4 The two manifolds

```
cm1: normal = normal, penetration = -most_sep, collision_point = cp1,
     active = is_colliding,
     v_rest = vn(cp1) * min(a.restitution, b.restitution),
     acc carry-over gated on (ws1.active & is_colliding)
cm2: same normal/penetration, collision_point = cp2,
     active = is_colliding & both_points_in_neg_space,
     v_rest = vn(cp2) * min(a.restitution, b.restitution),
     acc carry-over gated on (ws2.active & is_colliding & both_points_in_neg_space)
return stack([cm1, cm2], axis=0)
```

So: index 0 is the *deeper* contact, index 1 the second contact, present only when the incident face is fully
inside the reference half-plane.

---

## 4. Joints

Two kinds share one formulation: revolute (`is_fixed_joint = 0`) and fixed (`is_fixed_joint = 1`).
`should_resolve = !(inv_m_a == 0 && inv_m_b == 0) && joint.active && a.active && b.active`
(note: it does *not* check `inverse_inertia`).

Helpers:

```
sum_inv_mass    = zero_to_one(inv_m_a + inv_m_b)
sum_inv_inertia = zero_to_one(inv_I_a + inv_I_b)
r_a = rmat(a.rotation) @ joint.a_relative_pos
r_b = rmat(b.rotation) @ joint.b_relative_pos
a_point = a.position + r_a ;  b_point = b.position + r_b
joint_point = (a_point/m̂_a + b_point/m̂_b) / (1/m̂_a + 1/m̂_b)   with m̂ = zero_to_one(inv_m)
joint_point = (inv_m_a == 0) ? a_point : ((inv_m_b == 0) ? b_point : joint_point)
```

`joint_point` is written back into `state.joint.global_position[j]` on every solver iteration.

### 4.1 Velocity-level solve (`resolve_joint`, `joint.py:34-120`)

```python
a_v = a.velocity + sv_cross(a.angular_velocity, joint_point - a.position)
b_v = b.velocity + sv_cross(b.angular_velocity, joint_point - b.position)
r_v = b_v - a_v

impulse_direction = r_v / zero_to_one(|r_v|)                  # only used for the effective mass

# NOTE: `impulse` is a VECTOR: the position bias is added to the *unnormalised* relative velocity
impulse = (r_v + baumgarte_coefficient_joints_v * (b_point - a_point))
         / zero_to_one(sum_inv_mass
                       + cross(r_a, impulse_direction)² * inv_I_a
                       + cross(r_b, impulse_direction)² * inv_I_b)   # NOTE: cross, not dot; ² of a scalar
impulse *= joint_stiffness
```

(As written: `jnp.square(jnp.cross(r_a, impulse_direction)) * inv_I_a` — the squared *scalar* cross product,
not the perpendicular-mass term of a textbook point constraint. Speed-dependent, direction-preserving, with a
position bias mixed in before the division.)

```
a_dv = + inv_m_a * impulse          b_dv = - inv_m_b * impulse
a_drv = + inv_I_a * cross(r_a, impulse)      b_drv = - inv_I_b * cross(r_b, impulse)
```

Positional correction (no slop, no max-correction, applied **every** solver iteration):

```
a_dp =  ((b_point - a_point) / sum_inv_mass) * inv_m_a * baumgarte_coefficient_joints_p
b_dp = -((b_point - a_point) / sum_inv_mass) * inv_m_b * baumgarte_coefficient_joints_p
```

### 4.2 Rotational (angular) solve — limits and fixed joints

```
relative_rotation        = b.rotation - a.rotation - joint.rotation
target_relative_rotation = clip(relative_rotation, joint.min_rotation, joint.max_rotation)
rj_bias = (relative_rotation - target_relative_rotation) * baumgarte_coefficient_rjoint_limit_av
fj_bias = (b.rotation - a.rotation - joint.rotation)      * baumgarte_coefficient_fjoint_av

raw_dav = (b.angular_velocity + b_drv) - (a.angular_velocity + a_drv)   # includes the linear impulse's torque
dav = joint.is_fixed_joint
        ? raw_dav + fj_bias
        : (sign(raw_dav) == sign(rj_bias)) * (raw_dav + rj_bias)        # bool * float
r_impulse = dav / sum_inv_inertia
is_applying_r_impulse = joint.is_fixed_joint
                      | (joint.motor_has_joint_limits & (target_relative_rotation != relative_rotation))
r_impulse *= is_applying_r_impulse
a_drv += r_impulse * inv_I_a
b_drv -= r_impulse * inv_I_b
```

Semantics worth pinning down:
* a fixed joint drives `b.rotation - a.rotation → joint.rotation` with gain `fjoint_av` (default 2.0);
* a revolute joint only gets a *limit* impulse when `motor_has_joint_limits` is true **and** the relative
  rotation is outside `[min_rotation, max_rotation]`; the impulse is gated by
  `sign(raw_dav) == sign(rj_bias)` (with `sign(0) = 0`), i.e. the correction is applied only when the relative
  angular velocity points the same way as the violation, and suppressed when a motor is already driving it;
* `acc_r_impulse` is **not** accumulated for limits; it is accumulated only for fixed joints.

### 4.3 Warm starting (`resolve_joint_warm_start`, `joint.py:7-31`)

```
should_resolve = joint.active & !(inv_m_a == 0 && inv_m_b == 0) & a.active & b.active
impulse = joint.acc_impulse                                  # (2,)
a_dv =  impulse * inv_m_a     b_dv = -impulse * inv_m_b
a_drv =  inv_I_a * cross(r1, impulse)          r1 = rmat(a.rotation) @ a_relative_pos
b_drv = -inv_I_b * cross(r2, impulse)          r2 = rmat(b.rotation) @ b_relative_pos
a_drv += joint.acc_r_impulse * inv_I_a
b_drv -= joint.acc_r_impulse * inv_I_b
```

Applied to all `J` joints in parallel (vmap) and then scatter-added per body, i.e. **not** sequential.

### 4.4 Returned values and accumulation (`resolve_joint` → `make_joint_resolver_fn`)

`resolve_joint` returns
`(a_dv, b_dv, a_drv, b_drv, a_dp, b_dp, joint_point, impulse + joint.acc_impulse, ws_r_impulse)` with
`ws_r_impulse = is_fixed_joint ? r_impulse + joint.acc_r_impulse : 0.0`, **all zeroed** when
`!should_resolve` (this also resets `global_position` to `(0,0)` and both accumulators of inactive joints).

The driver stores `global_position`, `acc_impulse` (= new absolute accumulator) and `acc_r_impulse` for that
joint slot, then applies `a_dv/b_dv/a_drv/b_drv` with `.at[].add` to the polygon arrays and the circle arrays
(index offset `-P`, masked to zero for the wrong container) and `a_dp/b_dp` to the **positions**.
Joints are processed in a sequential `lax.scan` over `0..J-1` (Gauss–Seidel).

### 4.5 Motor (`apply_motor`, `joint.py:142-181`), applied once per step before warm starting

```
should_resolve = !(inv_m_a == 0 && inv_m_b == 0) & joint.active & a.active & b.active
                 & joint.motor_on & (motor_action != 0) & !joint.is_fixed_joint

axial_mass      = 1 / zero_to_one(inv_I_a + inv_I_b)                     # = 1/inv_I_sum
motor_power     = base_motor_power * joint.motor_power * dt * axial_mass  # default 900 * 1 * (1/60) * axial_mass
av_target       = b.angular_velocity - a.angular_velocity
                  - joint.motor_speed * motor_action * base_motor_speed   # base_motor_speed = 6.0 rad/s
torque_direction= tanh(av_target * motor_decay_coefficient)               # default 0.1
```

Power limiting near the joint limits (only when `motor_has_joint_limits`):

```
relative_rotation = b.rotation - a.rotation - joint.rotation
target            = clip(relative_rotation, min_rotation + motor_joint_limit, max_rotation - motor_joint_limit)
rj_bias           = relative_rotation - target
attenuation       = (rj_bias == 0 || !motor_has_joint_limits) ? 1.0
                                 : max(0.0, 1.0 - |rj_bias| / motor_joint_limit)   # motor_joint_limit = 0.1
motor_power      *= max(attenuation, (sign(rj_bias) != sign(motor_action)) ? 1.0 : 0.0)
```

(`jnp.maximum(float, bool)` promotes the bool; the second term restores full power when the motor pushes
*away* from the limit.)

```
a_drv = + motor_power * torque_direction * inv_I_a
b_drv = - motor_power * torque_direction * inv_I_b
```

zeroed when `!should_resolve`. Notes:
* `av_target` is the *signed* speed error; `tanh(0.1·x)` saturates near `±1` for `|x| > ~20 rad/s`, so the
  motor behaves as a bounded-torque servo with a soft dead-band, not a hard velocity clamp;
* `motor_action` is the caller-supplied scalar (Kinetix: `[-1, 1]`, 0 = no motor torque at all because of the
  `motor_action != 0` gate);
* the engine has **no binding/mapping layer**: `actions` is a flat `(J + T,)` vector, element `j` for joint
  slot `j`, element `J + t` for thruster slot `t`. "Motor binding" (`num_motor_bindings`,
  `motor_auto`, action→slot maps) lives in Kinetix (`kinetix/environment/utils.py`), not in jax2d;
* `step` computes an unused `max_speed` in `_calc_motors` — dead code, drop it but note it.

---

## 5. Thrusters (`engine.py:822-865`)

Applied once per step, after motors, before warm starting. For every thruster slot `t` (`vmap`, then
scatter-add, so several thrusters on one body sum):

```
parent = select_shape(state, thruster.object_index)
pos    = rmat(parent.rotation) @ thruster.relative_position
angle  = thruster.rotation + parent.rotation
dir    = (cos(angle), sin(angle))
force  = thruster.power * thruster.active * base_thruster_power * thruster_actions[t] * dt
         # base_thruster_power = 10.0; thruster.active is bool → 1.0/0.0
drv    = parent.inverse_inertia * cross(pos, dir) * force        # (scalar) angular impulse
dv     = parent.inverse_mass * dir * force                       # (2,) linear impulse
```

Applied as `velocity += dv`, `angular_velocity += drv` on the parent's container (`object_index < P` →
polygons else circles with `-P`). `dt` is folded in, so `force` is an impulse (no `/dt` later). No
`inverse_mass != 0` guard is needed (static bodies have `inverse_mass = 0`).

`thruster.global_position` is only a cache, recomputed at the end of the step (§7 step 11); physics never reads it.

---

## 6. Solver

Ten sequential sweeps (`num_solver_iterations = 10`) of
`joints (sequential) → rr (batched) → cr (batched) → cc (batched)`. This is accumulated-impulse (PGS /
sequential impulse) with warm starting, per-contact non-penetration + Coulomb friction.

### 6.1 Per-contact solve (`resolve_collision`, `collision.py:39-140`)

```python
r1 = m.collision_point - a.position
r2 = m.collision_point - b.position
av = a.velocity + sv_cross(a.angular_velocity, r1)
bv = b.velocity + sv_cross(b.angular_velocity, r2)
dv = bv - av
vn = dot(dv, m.normal)

rn1, rn2 = dot(r1, m.normal), dot(r2, m.normal)
inv_mass_normal = a.inverse_mass + b.inverse_mass
                + a.inverse_inertia * (dot(r1,r1) - rn1²)
                + b.inverse_inertia * (dot(r2,r2) - rn2²)

# velocity bias from penetration (Baumgarte), with slop and one-sided clamp
bias = -baumgarte_coefficient_collision / dt * min(0.0, -m.penetration + slop)     # 0.2/ dt, slop 0.01

# normal impulse: target velocity solved against accumulated-impulse clamp
impulse_normal_mag = (-vn + bias - m.restitution_velocity_target) / zero_to_one(inv_mass_normal)
new_acc_n          = max(m.acc_impulse_normal + impulse_normal_mag, 0.0)
impulse_normal_mag = new_acc_n - m.acc_impulse_normal          # delta actually applied this iteration
impulse_normal     = impulse_normal_mag * m.normal

a_dv = -a.inverse_mass * impulse_normal ; b_dv = +b.inverse_mass * impulse_normal
a_drv = -a.inverse_inertia * cross(r1, impulse_normal)
b_drv = +b.inverse_inertia * cross(r2, impulse_normal)

# friction: recompute relative velocity AFTER the normal impulse (tangent impulse is applied to that)
dv = (b.velocity + b_dv) + sv_cross(b.angular_velocity + b_drv, r2)
   - (a.velocity + a_dv) - sv_cross(a.angular_velocity + a_drv, r1)
tangent = vs_cross(m.normal, 1.0)                 # = (n.y, -n.x)
vt  = dot(dv, tangent)
rt1, rt2 = dot(r1, tangent), dot(r2, tangent)
inv_mass_tangent = a.inverse_mass + b.inverse_mass
                 + a.inverse_inertia * (dot(r1,r1) - rt1²)
                 + b.inverse_inertia * (dot(r2,r2) - rt2²)

mu = sqrt((a.friction * base_friction)² + (b.friction * base_friction)²)   # base_friction = 0.4
impulse_tangent_mag = -vt / zero_to_one(inv_mass_tangent)
max_friction_impulse = mu * new_acc_n                                       # cone uses the NEW normal acc.
new_acc_t = clip(m.acc_impulse_tangent + impulse_tangent_mag, -max_friction_impulse, +max_friction_impulse)
impulse_tangent_mag = new_acc_t - m.acc_impulse_tangent
impulse_tangent = impulse_tangent_mag * tangent

a_dv -= a.inverse_mass * impulse_tangent
a_drv -= a.inverse_inertia * cross(r1, impulse_tangent)
b_dv += b.inverse_mass * impulse_tangent
b_drv += b.inverse_inertia * cross(r2, impulse_tangent)

should_resolve = m.active & !(a.inverse_mass == 0 && b.inverse_mass == 0) & does_collide & a.active & b.active
return should_resolve ? (a_dv, b_dv, a_drv, b_drv, new_acc_n, new_acc_t) : all zeros
```

Points to reproduce exactly:
* the normal accumulator is clamped to `>= 0` (one-sided constraint; the contact can pull only indirectly
  through other contacts);
* the restitution target is subtracted on **every** iteration (not only the first), so a bouncing contact
  keeps aiming at `v_rest`;
* the tangent impulse is computed from the relative velocity *after* the normal impulse, and its bound uses the
  freshly clamped normal accumulator (this is why the order normal→tangent matters);
* `mu` is the **hypot of the two scaled frictions**, not a geometric mean, and `base_friction` multiplies each
  body's friction individually before the hypot;
* when `should_resolve` is false all six outputs — including both accumulators — are zero, so filtered pairs
  (`does_collide == false`), inactive bodies and static–static pairs drop their stored impulse;
* `bias` is positive when `penetration > slop` (pushing apart) and exactly 0 when `penetration <= slop`
  (velocity-level slop, no position projection for contacts — unlike joints, which do move positions).

### 6.2 Warm starting for contacts (`resolve_warm_starting_impulse`, `collision.py:14-37`)

```
r1 = m.collision_point - a.position ; r2 = m.collision_point - b.position
tangent = vs_cross(m.normal, 1.0)
impulse = m.acc_impulse_normal * m.normal + m.acc_impulse_tangent * tangent
a_dv = -impulse * a.inverse_mass   ; b_dv = +impulse * b.inverse_mass
a_drv = -a.inverse_inertia * cross(r1, impulse)
b_drv = +b.inverse_inertia * cross(r2, impulse)
should_resolve = m.active & !(inv_m_a == 0 && inv_m_b == 0) & does_collide & a.active & b.active
→ zeroed if false
```

Applied for **all** pairs in one vmap, then scatter-added (`engine.py:267-353`). For `rr`, both manifolds of a
pair are warm-started: manifold 0 first, the local body copies updated, then `resolve_warm_starting_impulse`
is called again for manifold 1 with those (already-boosted) body velocities and the two results are **summed**
(the second call's result does not depend on the body velocities, only on the positions, so this is equivalent
to summing both manifolds' impulses). `cr`/`cc` have a single manifold.

### 6.3 Batched collision sweeps (`make_impulse_resolver_fn`, `engine.py:356-472`)

Per group (`rr`, `cr`, `cc`) and per solver iteration.
With the default capacities: `nrr = 60 → n_batches = ceil(60/16) = 4`, padded index length `64` (4 padding
lanes); `ncr = 144 → n_batches = 9`, padded length `144` (no padding); `ncc = 66 → n_batches = 5`, padded
length `80` (14 padding lanes).

```python
active = manifolds.active                    # rr: active[:,0] | active[:,1]
ordering = argsort(active)                   # ascending: inactive (0) first, active last
flat = [-1] * (n_batches*batch_size);  flat[:n_manifolds] = ordering
# batches are STRIDED slices of `flat` (so the actives are spread across batches):
for step in range(n_batches):
    batch = [flat[step + n_batches*i] for i in range(batch_size)]
    # all `batch_size` lanes read the SAME pre-batch state, compute in parallel (vmap),
    # then: velocity deltas are scatter-ADDED, manifold accumulators are scatter-SET (absolute values)
```

The strided layout comes from `indexes.reshape((batch_size, n_batches)).T`; batch `s` contains flat positions
`p ≡ s (mod n_batches)`.

Per lane (`_resolve_single_manifold(index, secondary)`):

```
s1_index, s2_index = index_pairs[index]                     # index == -1 ⇒ reads index_pairs[-1]
does_collide = collision_matrix[...]                        # §2.3
s1, s2       = bodies of the group's containers
m            = is_rr ? manifolds[index, secondary] : manifolds[index]
res          = resolve_collision(s1, s2, m, does_collide, params)   # §6.1
if index == -1: res = 0 for all six outputs
```

Then, per batch, `manifolds.acc_impulse_normal/tangent` are set at `indexes` (`indexes,secondary` for `rr`) and
the velocity deltas are `.at[index_pairs[batch,0]].add(s1_dv)`, `.at[index_pairs[batch,1]].add(s2_dv)`
(and the `_drv` into angular velocity), with polygon/circle destination arrays masked by the group's static
`shape1_poly`/`shape2_poly` flags.

`rr` runs the **whole batch loop twice**: `secondary = 0` then `secondary = 1` (all first contacts before all
second contacts in a step's sweep; the second pass reuses batch index 0..n-1 but with `secondary = 1`).

Consequences:
* the algorithm is block-Jacobi within a batch (lanes do not see each other) and Gauss–Seidel across batches;
* padding lanes (`index == -1`) contribute exactly zero velocity change but **do** write zeros into the
  accumulator row `-1` (negative index ⇒ the last manifold row). This can clobber the last pair's stored
  accumulator when the padding lane runs at the same or a later scan step than the real write. In JAX duplicate
  indices within one scatter are implementation-defined; CPU behaves as last-write-wins in index order. A port
  that wants bit-comparability should (a) process lanes in batch order and (b) let the later write win, and
  then verify that the last pair's accumulator is being zeroed exactly as in the reference.

### 6.4 Where impulses live

* `acc_impulse_normal` / `acc_impulse_tangent` — per-manifold accumulated contact impulses. Written back into
  `state.acc_{rr,cr,cc}_manifolds` at the end of the step **only if `do_warm_starting`**; they are otherwise
  local to the step (and then the carry-over in §3 always sees the stale zeros).
* `acc_impulse` (2,) / `acc_r_impulse` () — per-joint accumulators, written into the joint state every
  iteration of every step (independently of `do_warm_starting`); `acc_r_impulse` is only non-zero for fixed
  joints.

### 6.5 Position/velocity clamping (`clip_state`, `engine.py:56-93`)

Applied at the end of every step, after the position integration, per shape (both containers):

```
position         = clip(position, -15.0, +15.0)          # per component (clip_position)
velocity         = clip(velocity, -100.0, +100.0)        # per component (clip_velocity)
angular_velocity = clip(angular_velocity, -50.0, +50.0)  # (clip_angular_velocity)
```

`rotation` is **not** clamped and not wrapped. Note the position clamp is symmetric about 0 and is the same for
x and y (`15`), so a world larger than ±15 is silently squashed — the reference engine assumes the ±5..±15 box.

---

## 7. One step, in exact order (`PhysicsEngine.step`, `engine.py:763-931`)

```
input: state, params (SimParams), actions (J + T,) float32   [assert_shape]

1.  motor_actions    = actions[:J]
    thruster_actions = actions[J:]

2.  GRAVITY (both containers, masked by static-ness):
    polygon.velocity += gravity * dt * (polygon.inverse_mass != 0)[:, None]
    circle.velocity  += gravity * dt * (circle.inverse_mass  != 0)[:, None]

3.  MANIFOLDS (all pairs, vmap, reads state.acc_* for warm-start carry-over):
    rr_manifolds (nrr,2), cr_manifolds (ncr,), cc_manifolds (ncc,)

4.  MOTORS (vmap over J, then scatter-add into angular velocities)

5.  THRUSTERS (vmap over T, then scatter-add into velocities + angular velocities)

6.  WARM START if do_warm_starting, in this order:
      ws_rr  (contacts, incl. both manifolds of each rr pair)
      ws_cr
      ws_cc
      ws_joints
    (contact warm start happens BEFORE joint warm start)

7.  for iteration in 1..10:
        joints   (sequential scan j = 0..J-1: velocity + POSITION corrections, accumulators updated)
        rr       (batched: secondary 0 sweep, then secondary 1 sweep)
        cr       (batched)
        cc       (batched)

8.  if do_warm_starting: state.acc_rr_manifolds = rr_manifolds; acc_cr = cr; acc_cc = cc

9.  INTEGRATE (semi-implicit Euler, positions use the post-impulse velocities):
    position += velocity * dt
    rotation += angular_velocity * dt          # unwrapped

10. CLIP (§6.5)

11. thruster.global_position = parent.position + rmat(parent.rotation) @ thruster.relative_position
    (vmap over ALL T thruster slots, using the post-step state; cache only)

return (state, (rr_manifolds[:,0], cr_manifolds, cc_manifolds))
```

Observations that matter for a port:
* gravity is integrated into velocity **before** manifold generation, so the restitution target `v_rest`
  includes one step's worth of gravity (this is the reason the docstring warns that restitution 1.0 creates
  energy);
* motors and thrusters act once per step as instantaneous impulses, *before* the solver, and are not warm
  started or clamped;
* joint positional correction is applied **10 times** per step (0.7 gain × 10), while contact penetration is
  handled purely at the velocity level (Baumgarte bias, no position projection);
* nothing zeroes `state.joint.acc_impulse` between steps: warm starting for joints uses the accumulator left by
  the previous step, and the value is overwritten in the first solver iteration of the next step;
* `recompute_global_joint_positions(state, static)` (`engine.py:32-53`) is **not** called by `step`; it is an
  authoring/editor utility that refreshes `joint.global_position = pos_a + rmat(rot_a) @ a_relative_pos` and
  `thruster.global_position` for all slots. `step` only refreshes joint caches inside the solver (§4.1/§4.4) and
  thruster caches at step 11;
* all pair lists, batch counts and per-group closures (`rr_fn`, `cr_fn`, `cc_fn`, `ws_*_fn`, `j_fn`, `ws_j_fn`)
  are built once in `PhysicsEngine.__init__` from the static capacities; nothing about them depends on runtime
  state except the `active` masks used for ordering.

### 7.1 Parameter table (`SimParams`, all `float32` unless noted)

| name | default | used at |
|---|---|---|
| `dt` | `1/60` | gravity, thrusters, motor, contact bias, integration |
| `slop` | `0.01` | contact bias (`min(0, -penetration + slop)`) |
| `baumgarte_coefficient_joints_v` | `2.0` | joint velocity bias on position error |
| `baumgarte_coefficient_joints_p` | `0.7` | joint positional correction per iteration |
| `baumgarte_coefficient_fjoint_av` | `2.0` | fixed-joint angular bias |
| `baumgarte_coefficient_rjoint_limit_av` | `5.0` | revolute limit angular bias |
| `baumgarte_coefficient_collision` | `0.2` | contact bias (`-c/dt * min(0, -pen + slop)`) |
| `joint_stiffness` | `0.6` | multiplier on the joint linear impulse |
| `clip_position` | `15.0` | end-of-step position clamp |
| `clip_velocity` | `100.0` | end-of-step velocity clamp |
| `clip_angular_velocity` | `50.0` | end-of-step ω clamp |
| `base_motor_speed` | `6.0` | rad/s target scale |
| `base_motor_power` | `900.0` | motor impulse scale |
| `base_thruster_power` | `10.0` | thruster impulse scale |
| `motor_decay_coefficient` | `0.1` | `tanh` slope in the motor |
| `motor_joint_limit` | `0.1` | rad, attenuation window near limits |
| `base_friction` | `0.4` | multiplies each body's `friction` |

---

## 8. Nondifferentiable / branchy behaviour a port must reproduce

1. **Index-selecting reductions**: `argsort` (`b_v_on_axis.argsort()[:2]`, `active.argsort()`),
   `argmin` (closest edge, free slot), `argmax` (deeper contact point, `collision_point_index`). All must be
   *stable, ascending, first-occurrence-wins* (JAX default: stable). Gradient w.r.t. the selector is zero; the
   branch is piecewise constant in the state.
2. **Piecewise gates**: every `should_resolve`/`active`/`does_collide` conjunction, `sign(raw_dav)==sign(rj_bias)`,
   `sign(rj_bias) != sign(motor_action)`, `motor_action != 0`, `min(0, …)`, `max(…, 0)`,
   `clip(…)`, `d <= r`, `dist < r`, `most_sep < 0`, `both_points_in_neg_space`, `a_sep + 0.01 < b_sep`.
   All are `select`s on values (no NaN in the non-taken branch is required) — implement as `if`/`else` on
   *computed booleans*, never reordering them.
3. **Exact float-equality tests** used as classification: `x == 0` in `zero_to_one`, `inverse_mass != 0`,
   `inverse_inertia != 0` (static-ness), `width == 0`, `rj_bias == 0`, `sign(0) = 0`. Bit-exact values matter.
4. **`float32` transcendental details**: `π/2` and `π` enter as `float32(math.pi)`, so `rot_left` is *not*
   exactly antisymmetric; `rmat(r1_angle)` in the clipper uses `π + atan2(d.x, d.y)`; `tanh`, `sqrt`,
   `atan2`, `sin/cos` must be the f32 versions.
5. **Negative / out-of-range indexing**: `index - P` for circles, `index_pairs[-1]` for padding,
   `(a_face_index + 1) % n_vertices` with `a_face_index == -1`, `.at[ci]` writes past the end when counting
   pairs, and `.at[a_index].add(...)` where `a_index` belongs to the other container. JAX wraps negatives and
   *drops* out-of-bounds scatter updates; the port must not raise.
6. **Duplicate scatter indices**: `.at[idx].add` (order-insensitive value, non-associative float sum) and
   `.at[idx].set` (last-write-wins in practice, undefined in the spec) — see §6.3 for the one place it matters
   materially.
7. **Boolean-as-number arithmetic**: `bool * float`, `float * bool`, `jnp.maximum(float, bool)`,
   `1 - is_best` on booleans, `(1 - motor_on) * -1`. Convert explicitly (`1.0/0.0`).
8. **NaN hazards that the reference deliberately avoids**: every divisor passes through `zero_to_one`; a NaN
   reaching `min`/`max`/`argsort` would corrupt the *indices*, not just the values. Keep the guards.
9. **Sentinel values**: `-99999.0` (SAT), `[0,0]` initial incident indices, `-1` axis index, `-1` padding pair
   index, `256` in `joint.global_position`.
10. **No randomness, no iteration to convergence, no continuity assumptions**: exactly 10 sweeps, fixed pair
    list, fixed batch layout. Results are deterministic given the backend's scatter/reduction order.

---

## 9. Suggested validation for the port (in order of sensitivity)

1. `create_empty_sim()` → run 60 steps with a single falling rectangle; compare `position/rotation/velocity`
   to the reference within `1e-6` (this exercises gravity, cc/cr contact, clipping, slop).
2. Two stacked rectangles → exercises the 2-manifold rr path, `both_points_in_neg_space`, the `eps = 0.01`
   reference-face bias and the `secondary = 0/1` sweep order.
3. A rectangle resting on the floor with an inclined incident face → exercises the clipper and `argmax`.
4. Car scene from `examples/car.py` (two circle wheels + revolute motors) → motors, joint warm start,
   `cross(r, impulse)` sign conventions.
5. A fixed joint chain and a motorised joint with limits → `fj_bias`, `rj_bias`, power attenuation.
6. Thruster-only scene (no contacts) → exact force/impulse scaling (`dt`, `base_thruster_power`).
7. A 12/12 scene driven to the clip bounds → clip order relative to integration.
8. A body pushed against the floor until `position.y < -14.9` → verifies the position clamp interacts with the
   contact solver on the next step.
