# 03 — Kinetix visualiser (pixel renderer) — implementation-ready spec for an OCaml port

> **Provenance.** Derived by reading the reference sources
> ([FLAIROx/Kinetix](https://github.com/FlairOx/Kinetix),
> [MichaelTMatthews/Jax2D](https://github.com/MichaelTMatthews/Jax2D), both
> MIT licensed); code excerpts are the reference's, quoted to pin a semantic.
> Jax2D is the engine Kinetix embeds; the note describes it as it behaves when
> called from Kinetix. This note is the specification this port is written
> against — see `doc/plan.md` §4.

Derived by reading the reference sources.
Audience: an implementer writing a GPU-free OCaml renderer that reproduces the Kinetix
pixel observations **visually and geometrically**, and that can also emit / consume the
symbolic observations.

---

## 0. Scope and source map

| File | Role |
|---|---|
`kinetix/kinetix/render/renderer_pixels.py` | The whole visualiser (the only thing that produces images). |
`jaxgl/jaxgl/renderer.py` | `clear_screen`, `make_renderer` — a "patch" (tile) based software rasteriser: for each entity, run a fragment shader over a rectangular tile of the frame buffer. |
`jaxgl/jaxgl/shaders.py` | Generic fragment shaders: convex n-gon with inner edges, circle, `nearest_neighbour` texture lookup. |
`jaxgl/jaxgl/maths.py` | `signed_line_distance`, `dist_from_line`, `rmat`, `inv_rmat_sc`. |
`jax2d/jax2d/maths.py` | `rmat(θ) = [[cosθ, -sinθ],[sinθ, cosθ]]`. |
`kinetix/kinetix/render/textures.py` | Texture atlas loader; only 3 of its entries are used by the pixel renderer. |
`kinetix/kinetix/environment/env_state.py` | `EnvParams.pixels_per_unit = 100`, `num_shape_roles = 4`; `StaticEnvParams.screen_dim = (500, 500)`, `downscale = 4`, `max_shape_size = 2`. |
`jax2d/jax2d/sim_state.py` | `StaticSimParams` sizes (`num_polygons`, `num_circles`, `num_joints`, `num_thrusters`, `max_polygon_vertices = 4`, `num_static_fixated_polys = 4`). |
`kinetix/kinetix/render/renderer_symbolic_common.py` | Feature vectors used by both symbolic renderers. |
`kinetix/kinetix/render/renderer_symbolic_flat.py` | Flat-symbolic observation + its inverse. |
`kinetix/kinetix/render/renderer_symbolic_entity.py` | Per-entity observation + its inverse. |
`kinetix/kinetix/render/inverse_renderer_common.py` | Shared feature → `EnvState` reconstruction. |
`kinetix/examples/example_*.py` | Canonical display conversion (see §1.5). |

Everything below is the behaviour of *this* code. Where the brief assumed a feature that does
not exist in the code it is flagged explicitly (§2.8, §4.6, §7.2) — do not invent them.

---

## 1. Camera, coordinate convention, output image

### 1.1 There is no camera object

The "camera" is a fixed affine map compiled into the renderer. It has no pan/zoom/rotation
state. Inputs (all static, i.e. compile-time constants for a given env):

```
s_u   = env_params.pixels_per_unit            # default 100   (float/px scale numerator)
ds    = static_params.downscale               # default 4
W,H   = static_params.screen_dim              # default (500, 500)   (logical px)
M     = static_params.max_shape_size          # default 2.0 (world units)
```

Derived:

```python
ppud       = pixels_per_unit // downscale                      # int  -> px per world unit
screen     = (W // downscale, H // downscale)                  # ints -> output shape
pad        = M * ppud                                          # int  -> crop amount
canvas     = (screen[0] + 2*pad, screen[1] + 2*pad)            # internal canvas
```

(renderer_pixels.py:82-90)

### 1.2 World → pixel

```python
def _world_space_to_pixel_space(x):
    return (x + M) * ppud        # renderer_pixels.py:92-93
```

i.e. for a world point `w = (w_x, w_y)`:

```
p = (w + M) * ppud                     # internal canvas coordinates
```

After the final crop (§1.4) the `M*ppud` offset cancels exactly, so **in the final image**

```
p_final = w * ppud          (equivalently w = p_final / ppud)
```

Consequences that a port must respect:

* **Origin**: world `(0,0)` is the **corner** of the output image (pixel index `(0,0)`),
  not its centre.
* **Axes**: pixel dim 0 ↔ world `+x` (to the right), pixel dim 1 ↔ world `+y`
  (world `+y` is "up"; default gravity is `(0, -9.81)`, engine.py:1156). There is **no sign
  flip** in the mapping: index `j` increases with `+w_y`.
* **Scale** is isotropic: `ppud` px per world unit on both axes. Integer division
  `pixels_per_unit // downscale` is used, so with `pixels_per_unit = 100`:
  `ds=1 → 100`, `ds=2 → 50`, `ds=4 → 25` px/unit (and e.g. `pixels_per_unit=50, ds=4 → 12`,
  *not* 12.5).
* **Visible world extent** = `screen / ppud` units; with the defaults, `500/100 = 5` units
  on each axis, i.e. world `x ∈ [0,5]`, `y ∈ [0,5]`. (This is exactly what the UED samplers
  assume: `screen_dim_world = screen_dim / pixels_per_unit`, e.g. ued/mutators.py:76-82.)

### 1.3 Pixel sampling model (important for pixel-exactness)

Fragment shaders are evaluated at **integer pixel indices** (`idxs_patch` in
renderer.py:31-49), and the coordinate used inside the shader *is* the integer index.
Therefore:

> **The sample point of output pixel `(i, j)` is the world point `(i/ppud, j/ppud)`.**
> Not the pixel centre (`i+0.5`).

All inside/outside tests in §4 are evaluated at that point. Implementations that sample at
pixel centres will be shifted by half a pixel.

### 1.4 Canvas, crop, exact output size

The renderer draws on a canvas enlarged by `pad = M*ppud` on all four sides and then crops:

```python
crop_amount = M * ppud
return pixels[crop_amount:-crop_amount, crop_amount:-crop_amount]   # :284-285
```

So the **exact output size** is

```
image.shape = (W // downscale,  H // downscale, 3)        # (dim0 = x, dim1 = y, channels)
           = (125, 125, 3)   for the defaults (500,500, ds=4)
           = (500, 500, 3)   for ds=1
```

The pixel observation is `render_pixels(state) / 255.0` (`make_render_pixels_rl`, :296-306),
range `[0,1]`, plus a scalar `global_info = [gravity[1] / 10]`.

Naming: `screen_dim = (width, height)` — `screen_dim[0]` is the `x` extent (see
`ued/mutators.py:76-82`, and `half_screen_height = screen_dim[1]/ppu/2`). The observation
space confirms the axis order (`spaces.py:315-320`):
`Box(0., 1., tuple(a // downscale for a in screen_dim) + (3,), f32)` =
`(W//ds, H//ds, 3)`. So dim0 = `x` = width, dim1 = `y` = height, and the array is *not*
row-major in the usual image sense — see §1.5 for the display transpose.

The crop exists only to give partially off-screen shapes somewhere to be drawn; an
implementation that draws straight into the cropped canvas (with world→pixel
`p = w*ppud` and plain canvas clipping) produces the identical pixel set, because every
shader decision depends on the absolute pixel index, never on the patch origin.

Edge cases the reference has: `pad == 0` (if `pixels_per_unit < downscale`) would make
`pixels[0:-0]` an empty slice — do not reproduce; treat `pad == 0` as "no crop".

### 1.5 Display orientation (what the array means)

`pixels` is indexed `[x_index][y_index]`. Every example converts it to an image with

```python
pixels.astype(uint8).transpose(1, 0, 2)[::-1]      # examples/*.py, 3 sites
# shape (Ny, Nx, 3); row r  <-  y index Ny-1-r ; col c <- x index c
```

i.e. image rows run from world `y = max` (top) down to `y = 0` (bottom), and columns run
left→right with world `+x`. `imageio`/`plt.imshow` then show world `+y` upwards.
Colours are stored as floats in `0..255`; the export path does
`np.clip(f, 0, 255).astype(np.uint8)` (truncation, no rounding — example_data_loading.py:55).

### 1.6 Concrete numbers (defaults `pixels_per_unit = 100`, `screen_dim = (500,500)`)

| `downscale` | `ppud` | output | `pad` | canvas | `edge_thickness` | joint glyph px | thruster size `S` | thruster patch `D` |
|---|---|---|---|---|---|---|---|---|
1 | 100 | 500×500 | 200 | 900×900 | 2 | 6 | 16 | 23
2 | 50 | 250×250 | 100 | 450×450 | 1 | 3 | 8 | 12
4 | 25 | 125×125 | 50 | 225×225 | **0** | **1** (circle shader, not a texture) | 4 | 6
other | `100//ds` | `500//ds` | `2*ppud` | – | 2 | `ceil((6//ds)*ppu/100)` | `ceil((16//ds)*ppu/100)` | `floor(S*√2)+1`

`edge_thickness` and the joint-texture switch (`renderer_pixels.py:29-36,178-180`):

```python
edge_thickness = 2
use_textures_for_joints = True
if downscale == 2:   edge_thickness = 1
elif downscale == 4: edge_thickness = 0; use_textures_for_joints = False
```

Note `ppud` is *not* linear in `ds` when `ppu` is not a multiple of `ds`, and the glyph sizes
use yet another formula (see §2.6/§2.7) — in world units the joint glyph is `J/ppud`
(0.06, 0.06, 0.04 units for ds=1,2,4) and the thruster is `S/ppud` (0.16 units for all three).

### 1.7 Inverse (picking) mapping

Screen → world (used by the editor, not by the renderer):

```
w_x = i / ppud ,  w_y = j / ppud              (final image indices)
```

---

## 2. Draw list, per-entity geometry, colour mapping

### 2.1 Draw order (painter's algorithm, later overwrites earlier)

1. **Clear** the whole canvas to white `(255,255,255)` (:65, :90).
2. **Floor** — one convex quad, from `state.polygon[0]` (:194-203).
3. **Polygons** — `num_polygons` convex n-gons, in array order (:205-225).
4. **Circles** — `num_circles` discs, in array order (:227-243).
5. **Joints** — `num_joints` small sprites/circles, in array order (:245-266).
6. **Thrusters** — `num_thrusters` rotated sprites, in array order (:268-282).
7. **Crop** (:284-285).

Within each pass the patches are applied sequentially with `jax.lax.scan`
(renderer.py:52-57), so later indices paint over earlier ones (relevant when shapes overlap).

### 2.2 Colour tables (exact values)

```python
ROLE_COLOURS = [[160,160,160],   # role 0: none / plain body      (grey)
                [  0,204,  0],   # role 1: "the ball" (agent)     (green)
                [  0,102,204],   # role 2: goal                   (blue)
                [255,102,102]]   # role 3: death objects          (light red)
FIXATED_COLOUR = [80,80,80]
BACKGROUND_COLOUR = [255,255,255]
JOINT_COLOURS = [[255,255,255],   # index 0: motor off or fixed joint (white)
                 [255,255,  0],   # index 1: motor binding 0 (yellow)
                 [255,  0,255],   # index 2: motor binding 1 (magenta)
                 [  0,255,255],   # index 3: motor binding 2 (cyan)
                 [255,153, 51]]   # index 4: motor binding 3 (orange)
```

`ROLE_COLOURS` is indexed by `role = polygon_shape_roles[i] / circle_shape_roles[i]`
(role ids 0..3, `env_params.num_shape_roles = 4`; the one-hot width used by the symbolic
renderers is exactly this).

The "highlighted variants" in the brief do **not** exist in the renderer. The only colour
variant is the 4-way table inside `_get_colour` (:67-80):

```python
def _get_colour(shape_role, inverse_inertia):       # 2nd arg is really *inverse mass*
    base_colour = ROLE_COLOURS[shape_role]
    f            = (inverse_inertia == 0) * 1       # 1 <=> fixated / infinite mass
    is_not_normal= (shape_role != 0) * 1
    return jnp.array([base_colour,                  # idx 0: dynamic,  role 0
                      base_colour,                  # idx 1: dynamic,  role != 0
                      FIXATED_COLOUR,               # idx 2: fixated,  role 0
                      base_colour * 0.5])[2*f + is_not_normal]
```

Spelled out:

| shape | `role == 0` | `role != 0` |
|---|---|---|
dynamic (`inverse_mass != 0`) | `(160,160,160)` | `ROLE_COLOURS[role]` |
fixated (`inverse_mass == 0`) | `(80,80,80)` | `0.5 * ROLE_COLOURS[role]` |

Call sites pass **`inverse_mass`** (`:218`, `:236`), despite the parameter being named
`inverse_inertia`. For the floor the literal `0` is passed (:197), so the floor always takes
the "fixated" branch.

`state.polygon_highlighted` / `state.circle_highlighted` are editor-only flags: they are
never read by `renderer_pixels.py`. An OCaml visualiser can ignore them (or use them as an
out-of-band editor highlight without changing the observation).

### 2.3 Floor

One quad, always drawn (regardless of activity), built from polygon 0:

```python
floor_uniform = (
    _world_space_to_pixel_space(state.polygon.position[0, None, :] + state.polygon.vertices[0]),
    _get_colour(state.polygon_shape_roles[0], 0),
    jnp.zeros(3),          # edge colour = black
    True)                  # mask
pixels = big_quad_renderer(pixels, _world_space_to_pixel_space(jnp.zeros(2)), floor_uniform)
```

* Vertices are **world-space** `position[0] + vertices[0]`, transformed once (no rotation
  matrix: `vertices` are already local-to-world only via `+position`, and the floor is
  normally axis-aligned; formally this ignores polygon 0's `rotation` — replicate that bug).
* The patch starts at `(M*ppud, M*ppud)` and is `screen`-sized, i.e. it covers exactly the
  final cropped region; the geometry test (§4.2) then decides what is floor.
* Colour: `_get_colour(role[0], inverse_mass=0)` → `(80,80,80)` if `role[0]==0`, else
  `0.5*ROLE_COLOURS[role[0]]`.
* Edge: black, thickness `edge_thickness`, **inside** the boundary (§4.2).
* Default scene geometry (`create_empty_sim`, engine.py:1000-1011): position `(2.5,-4.8)`,
  vertices `±(2.5,5.2)` → world corners `(5,0.4),(5,-10),(0,-10),(0,0.4)`; the visible part is
  the band `y ∈ [0, 0.4]`, i.e. the bottom **8 %** of the image (`0.4*ppud` rows: ≈10 of 125 at
  `ds=4`, ≈40 of 500 at `ds=1`).
* Walls (`polygon[1]`, `polygon[2]`) and ceiling (`polygon[3]`) are **never drawn** (they are
  masked out in the polygon pass, §2.4, and are invisible against the white background).

### 2.4 Polygons (rectangles / lozenges)

```python
rectangle_patch_positions = _world_space_to_pixel_space(
        state.polygon.position - (M / 2.0)).astype(jnp.int32)          # truncation toward 0
rmats   = jnp.repeat(jax.vmap(rmat)(state.polygon.rotation)[:,None], max_polygon_vertices, 1)
verts_px= _world_space_to_pixel_space(
            state.polygon.position[:,None,:]
          + jax.vmap(jax.vmap(jnp.matmul))(rmats, state.polygon.vertices))
colours = jax.vmap(_get_colour)(state.polygon_shape_roles, state.polygon.inverse_mass)
edge_colours = jnp.zeros((num_polygons, 3))                            # black
mask    = state.polygon.active.at[: num_static_fixated_polys].set(False)
```

* Patch size: square of `M*ppud` px (200 px at ds=1, 50 at ds=4) centred on the body
  position — deliberately generous; the shader rejects pixels outside the polygon.
* All `max_polygon_vertices` (= 4) vertices are used, **regardless of `n_vertices`**.
  See §10 for the triangle consequence.
* Colour: `_get_colour(role, inverse_mass)` per shape (table in §2.2).
* Edges: black, `edge_thickness` px, drawn **inside** the polygon boundary; with
  `edge_thickness = 0` (default `downscale = 4`) there is no outline at all.
* `mask = False` for the first `num_static_fixated_polys = 4` polygons (floor, 2 walls,
  ceiling) — they are skipped here (the floor is drawn in step 2).

### 2.5 Circles

```python
circle_uniforms = (
    _world_space_to_pixel_space(state.circle.position),   # centre, continuous px
    state.circle.radius * ppud,                           # radius in px
    state.circle.rotation,                                # only used for the spoke
    jax.vmap(_get_colour)(state.circle_shape_roles, state.circle.inverse_mass),
    state.circle.active)
circle_patch_positions = _world_space_to_pixel_space(state.circle.position - M/2).astype(int32)
```

* Patch: `M*ppud` square centred (by truncation) on the centre.
* Fill: the role colour of `_get_colour`; rim: black, `edge_thickness` px **inside** the
  boundary; plus a 1-px black **rotation spoke** from the centre outwards (§4.3).
  The spoke is drawn even when `edge_thickness == 0`.
* No texture is involved for circles; the disc is fully procedural.

### 2.6 Joints

A joint is drawn **only as a small glyph at `state.joint.global_position`**. There is no
line/segment connecting the two bodies, and `a_relative_pos`/`b_relative_pos` are not used by
the renderer (they only appear in the symbolic observations).

```python
joint_patch_positions = jnp.round(_world_space_to_pixel_space(state.joint.global_position)
                                  - (joint_pixel_size // 2)).astype(jnp.int32)
joint_textures = where(joint.is_fixed_joint, FJOINT_TEXTURE_6_RGBA, RJOINT_TEXTURE_6_RGBA)
joint_colours  = JOINT_COLOURS[(motor_bindings + 1) *
                               (joint.motor_on & (~joint.is_fixed_joint))]
```

Sizes (`renderer_pixels.py:174-176`):

```python
joint_pixel_size = ceil((6 // downscale) * pixels_per_unit / 100) * joint_pixel_size_multiplier  # mult = 1
```

* `ds=1 → 6`, `ds=2 → 3`, `ds=4 → 1`.
* Colour index: `(binding+1)` when the motor is on **and** the joint is revolute, else `0`
  (white). So: revolute joint with motor off → white; with motor on → `JOINT_COLOURS[binding+1]`
  (yellow / magenta / cyan / orange for bindings 0..3); fixed joint → always white.
* Glyph: a 6×6 atlas sprite (revolute = rounded dot, fixed = black square with a coloured
  4×4 interior), scaled to `joint_pixel_size` px with nearest-neighbour sampling (§3.4),
  tinted by the joint colour, alpha-multiplied by `state.joint.active`.
* With `ds == 4` (`joint_pixel_size == 1`) texturing is disabled and a **procedural circle**
  is used instead: centre = `round(px)`, radius `0.5` → exactly one pixel of the joint colour
  (`fragment_shader_kinetix_joint_circle`, :112-115, using `jaxgl`'s
  `dist_sq < radius^2` test).

### 2.7 Thrusters

```python
thruster_pixel_size = ceil((16 // downscale) * pixels_per_unit / 100)          # S
thruster_pixel_size_diagonal = int(S * sqrt(2)) + 1                            # D (patch)
thruster_positions = jnp.round(_world_space_to_pixel_space(state.thruster.global_position)).astype(int32)
thruster_patch_positions = thruster_positions - (D // 2)
thruster_textures  = coloured_thruster_textures[state.thruster_bindings + 1]
thruster_rotations = state.thruster.rotation + rmat_of_parent_shape.rotation   # thruster + body rotation
```

* `S = 16, 8, 4` for `ds = 1, 2, 4`; `D = 23, 12, 6`.
* Rotation used = **thruster rotation + rotation of the parent shape**
  (`select_shape(state, thruster.object_index)`), matching the physics
  (`rotation = thruster.rotation + parent.rotation`, engine.py:830).
* Colour: the atlas sprite is **pre-tinted** per binding:
  `T_b = T.with_rgb(u < 9, *= JOINT_COLOURS[b+1]/255)` (`:51-54`) — so the body of the glyph
  takes the binding colour; `num_thruster_bindings=2` ⇒ bindings 0,1 → yellow, magenta.
* The glyph is drawn as a **rotated square of side `S`** (mask `tex_position ∈ [0,1]²`),
  point-sampled from the 16×16 atlas with alpha = binary (§3.3, §4.5).
* The sprite's "nose"/arrow points along **+local x**, which is exactly the thrust
  acceleration direction `(cos θ, sin θ)` used by the physics (engine.py:831-832). So the
  arrow shows the direction the thruster pushes.
* `alpha *= state.thruster.active`.

### 2.8 Things that are *not* drawn (do not invent them)

* No walls, no ceiling (only the floor slab).
* No joint lines/rods between bodies — joint glyphs only.
* No thruster "off" state visual difference other than `active == False` (invisible).
* No shadows, gradients, z-buffer, transparency levels, outlines other than the black
  `edge_thickness` rim, no motion blur, no velocity vectors.
* No capsule/rounded-rectangle primitive anywhere in kinetix, jaxgl or jax2d
  (`grep -ri capsule` → 0 hits). Rounded corners exist only inside the 6×6 joint atlas
  bitmaps.
* `polygon_highlighted` / `circle_highlighted` are not used.

---

## 3. The texture atlas (`render/textures.py`)

### 3.1 `load_texture` semantics — and the `[u][v]` orientation

```python
def load_texture(filename, render_size):
    img      = iio.imread(path)                     # (rows, cols, C) uint8
    jnp_img  = jnp.array(img).astype(jnp.int32)
    if jnp_img.shape[2] == 4:
        jnp_img = jnp_img.at[:, :, 3].set(jnp_img[:, :, 3] // 255)   # NB: floor-divide
    image    = Image.fromarray(np.array(jnp_img, dtype=np.uint8))
    jnp_img  = jnp.array(image.resize((render_size, render_size), Image.NEAREST), jnp.float32)
    return jnp_img.transpose((1, 0, 2))             # <-- TRANSPOSED
```

Three facts that matter:

1. `RGB` stays in `0..255` (float). **Alpha is integer-divided by 255**, so the result is a
   binary alpha `α ∈ {0, 1}`: any source alpha `< 255` becomes **0 (fully transparent)**.
   This silently discards anti-aliased edges *and* entire low-alpha regions
   (e.g. the orange flame pixels of the thruster atlas, §3.3).
2. The array is **transposed**: `T[u][v] = png[row = v][col = u]`.
   Throughout the shaders, `tex_coord[0]` indexes `dim 0` (= `u`) and `tex_coord[1]` indexes
   `dim 1` (= `v`). With the geometry of §4.4/§4.5 this means **`u` ↔ local x, `v` ↔ local y**
   (no flips).
3. `NEAREST` is the resample filter, so lenses of the editor icons stay crisp; sizes here are
   already the target size, so the resize is a no-op for the three atlas entries actually used
   by the renderer.

Atlas contents (`textures.py`):

| name | file | size | used by |
|---|---|---|---|
`RJOINT_TEXTURE_6_RGBA` | `rjoint.png` | 6×6 | `renderer_pixels` (revolute joint glyph) |
`FJOINT_TEXTURE_6_RGBA` | `fjoint.png` | 6×6 | `renderer_pixels` (fixed joint glyph) |
`THRUSTER_TEXTURE_16_RGBA` | `thruster.png` (rot90 k=3) | 16×16 | `renderer_pixels` (thruster glyph) |
`EDIT_/PLAY_/CIRCLE_/RECT_/TRIANGLE_/RJOINT_/FJOINT_/ROTATION_/SELECT_/THRUSTER_` (32×32) | editor.png etc. | 32×32 | `editor.py` UI palette only — **not** the pixel renderer |

So the "atlas" that matters is 3 entries: 6×6 revolute joint, 6×6 fixed joint, 16×16 thruster.

### 3.2 The 6×6 joint glyphs (exact, after loading)

`RJOINT` — alpha (`1` = opaque); `T[u][v]`, rows `v=5` (top) … `v=0`:

```
      u=0 1 2 3 4 5
v=5:   0  0 1 1 0  0
v=4:   0  1 1 1 1  0
v=3:   1  1 1 1 1  1
v=2:   1  1 1 1 1  1
v=1:   0  1 1 1 1  0
v=0:   0  0 1 1 0  0
```
RGB = `(255,255,255)` where alpha is 1, `(0,0,0)` elsewhere (irrelevant). 20 opaque pixels;
the silhouette is a "plus with cut corners" = a rounded dot.

`FJOINT` — alpha is 1 **everywhere** (so it overpaints its whole 6×6 patch), RGB:

```
      u=0 1 2 3 4 5
v=5:   K  K K K K K
v=4:   K  W W W W K
v=3:   K  W W W W K
v=2:   K  W W W W K
v=1:   K  W W W W K
v=0:   K  K K K K K
```
`K = (0,0,0)`, `W = (255,255,255)`. Rendered result: a 6×6 black square with a 4×4
joint-coloured interior (black survives tinting because `0 * c = 0`).

Blending (`fragment_shader_kinetix_joint_texture`, :117-135):

```python
tex_frag = nearest_neighbour(texture, tex_coord)   # tex_coord = 6*unit - 0.5
tex_frag[3] *= mask                                 # mask = joint.active
tex_frag[0:3] *= colour / 255.0                     # JOINT_COLOURS entry
out = tex_frag[3]*tex_frag[0:3] + (1-tex_frag[3])*current
```

### 3.3 The 16×16 thruster glyph (exact, after loading and `rot90(k=3)`)

Loading applies `jnp.rot90(..., k=3)` to the already-transposed array
(`textures.py` last line), so the arrays below are final: `T[u][v]`, rows `v=15` (top) … `v=0`.
`.` = transparent (alpha 0). Letter legend:

```
K = (0,0,0)   g = (93,93,93)   m = (132,132,132)   l = (196,196,196)   W = (255,255,255)
```

```
v=15  . . . . . K K . . . . . . . . .
v=14  . . . K K K K . . . . . . . . .
v=13  . K K K g g K m m m . . . . . .
v=12  K K g g g g K l l l m m . . . .
v=11  K g g g g g K l l l m m . . . .
v=10  K g g g g g K l l l m m . . . .
v= 9  K g g g g g K l l l l l m m . .
v= 8  K g g g g g K W W l l l l l m .
v= 7  K g g g g g K W W W l l l l m m
v= 6  K g g g g g K W W l l l m m l l
v= 5  K g g g g g K W l l m m . . m m
v= 4  K g g g g g K l l m m . . . . .
v= 3  K K g g g g K l l m m . . . . .
v= 2  . K K K g g K m m . . . . . . .
v= 1  . . . K K K K . . . . . . . . .
v= 0  . . . . . K K . . . . . . . . .
```

Notes:

* The original PNG additionally contains orange flame pixels (`≈(253,124,5)` … `(252,143,2)`)
  whose alpha is `1..8`; because of `alpha // 255` they are **dropped** on load. The final
  glyph therefore has only greys/white/black.
* `colour_thruster_texture` multiplies **only `dim 0` indices 0..8** by the binding colour:
  `T_b = T; T_b[0:9, :, 0:3] *= JOINT_COLOURS[b+1]/255`. Only that slice is tinted; the
  right-hand cone (`u = 9..15`) keeps its greys.
* Alpha is binary, so the sprite has hard, aliased edges — no anti-aliasing anywhere.

### 3.4 Texture sampling rule (nearest neighbour)

```python
def nearest_neighbour(texture, tex_coord):
    tex_coord = jnp.round(tex_coord).astype(jnp.int32)     # round-half-to-EVEN
    return texture[tex_coord[0], tex_coord[1]]             # index = (u, v) = (dim0, dim1)
```
Out-of-range indices are clamped by JAX (`index = clamp(index, 0, n-1)`); implement the clamp
explicitly.

* Joint glyph (`:117-135`): `tex_coord = (6*u, 6*v) - 0.5`, **no epsilon**.
* Thruster (`:141-165`): `tex_coord = (16*t_x, 16*t_y) - 0.5 + 0.001`.

Because the glyph is drawn at `joint_pixel_size` px (`J`), the sampling is
"scale 6 → J with point sampling". Per output pixel `i ∈ 0..J-1`, with
`unit = i / (J-1)`:

```
texel_J(i) = clamp( round(6 * unit - 0.5), 0, 5 )
```
which gives
`J=6 → 0,1,2,3,4,5`, `J=3 → 0,2,5` (`round(5.5)=6 → clamp 5`), `J=2 → 0,5`.
(For `J == 1` `unit` is `0/0 = NaN`; the reference avoids this by switching to the
procedural circle at `ds == 4`. Keep that switch.)

### 3.5 Anti-aliasing, circles, triangles — where the glyphs come from

* There is **no anti-aliasing at all**: every coverage test is a hard boolean
  (`<=`, `<`, `>`), and all sprites have binary alpha. The only "smoothing" is that the
  geometric rim is a distance test rather than a scan-line pattern, which makes diagonals
  look stair-free in shape but still 1-bit.
* The **circle** in the observation is *not* a texture: it is the procedural disc of §4.3
  (the 32×32 `circle.png`/`triangle.png`/`square.png` are editor UI icons only).
* There is no triangle primitive in the pixel renderer (§4.2 handles n-gons; the 4-vertex
  shader is used for everything polygonal).

---

## 4. Exact primitive geometry

Notation: `p = (p0, p1)` is an integer pixel index; `cross(a,b) = a0*b1 - a1*b0`;
`rmat(θ) = [[cosθ, -sinθ],[sinθ, cosθ]]`. All quantities below are in pixel units unless
stated.

### 4.1 Vertex transform (polygons) — how rotation is applied

Local vertices `v_local[i]` (world units, body frame, clockwise in a y-up frame) are mapped:

```
v_world[i] = position + rmat(rotation) · v_local[i]
v_px[i]    = (v_world[i] + M) * ppud        # == v_world[i]*ppud in the cropped frame
```

`rmat` is the standard CCW rotation, so `rotation` spins the body counter-clockwise on screen
(i.e. counter-clockwise in the displayed image, which has `+y` up).
Note the default body vertices from `sample_dimensions` (ued/util.py:39-46) are
`[+(hx,hy), +(hx,-hy), (-hx,-hy), (-hx,hy)]` — i.e. top-right, bottom-right, bottom-left,
top-left: clockwise in the y-up frame, which is exactly what the inside test of §4.2 expects.

### 4.2 Filled convex n-gon with an inner edge rim (polygons + floor)

Reference: `make_fragment_shader_convex_ngon_with_edges(n, edge_thickness)`
(shaders.py:107-124), with `n = max_polygon_vertices = 4`.

For each pixel `p`, with vertices `V[0..n-1]` in pixel space and
`V[i+1] = V[(i+1) mod n]`:

```
inside := ∧_{i=0..n-1}  d_i(p) <= 0
    where d_i(p) = cross(V[i+1] - V[i], p - V[i]) / |V[i+1] - V[i]|       # true perpendicular distance, px

rim    := inside ∧ ∨_i ( -edge_thickness < d_i(p) <= 0 )

out(p) = if not (inside ∧ mask) then current
         else if rim            then edge_colour  (black, (0,0,0))
         else                        fill_colour
```

Consequences to replicate:

* Interior is where all `d_i <= 0`; boundary (`d_i == 0`) pixels count as **inside**.
* The rim is a band of width `edge_thickness` **inside** each edge, so a polygon thinner than
  `2*edge_thickness` renders entirely black. With `edge_thickness = 0` (the default!) the rim
  test `0 < d_i` is never true, so `rim` is empty and only the fill shows.
* Degenerate edges (`V[i+1] == V[i]`) give `0/0 = NaN`; `NaN <= 0` is false → `inside` false →
  **nothing is drawn** for that shape. This is how fully-zeroed (inactive) polygons end up
  invisible even without the mask.
* Edge colour is always black for both the polygon pass (`jnp.zeros((num_polygons,3))`) and the
  floor pass (`jnp.zeros(3)`).
* The whole shape is evaluated per pixel over a bounded tile; there is no scanline filling, so
  "inside" is decided by geometry at the sample point, not by the transformed bounding box.

### 4.3 Filled circle + rim + rotation spoke

Reference: `fragment_shader_kinetix_circle` (renderer_pixels.py:95-110).
Uniforms: `(centre C, radius r, rotation θ, colour, mask)`; `r` and `C` already in pixels.

```
q   = |p - C|                                  # Euclidean, px
n   = ( sin θ , -cos θ )                       # unit vector: body "down" rotated by θ
in  = q <= r
rim = q > r - edge_thickness
dl  = | cross(C - p, n) |                      # == |perp distance from p to the line C + t·n|
spoke = (dl < 1) ∧ ( dot(n, p - C) <= 0 )      # half-line from C in direction -n
paint = select(in ∧ mask,
               select(rim ∨ spoke, (0,0,0), colour),
               current)
```

* `rim` uses the **Euclidean** distance (note `<=` for inside, `>` for rim, so the outermost
  1-px shell is decided by geometry, `edge_thickness` px thick).
* The spoke is a 1-px-wide black half-line pointing along `-n = (-sin θ, cos θ)`, i.e. the
  body's local `+y` axis rotated by `θ` (for `θ=0` it points straight up, if you draw the
  image with `+y` up). It is drawn **even when `edge_thickness == 0`**, so every circle
  always has one.
* `dl` uses the raw cross product (no division), which is a true distance because `n` is a
  unit vector; `dl < 1` is a 1-px-wide band, not a Bresenham line.
* With `edge_thickness == 0`: `rim` = `q > r` = ∅ inside the disc → no outline.

### 4.4 Joint glyph blit

Parameters: sprite `T` (6×6, §3.2), tint colour `c`, patch size `J = joint_pixel_size`,
`Pw = w_joint * ppud` (continuous) and `start = round(Pw - J//2)` (component-wise,
round-half-to-even — the reference rounds **after** subtracting, which differs from
`round(Pw) - J//2` at ties).

```
for each canvas pixel index i (0-dim) in [start0, start0+J-1], j (1-dim) in [start1, start1+J-1]:
    u = if J > 1 then (i - start0)/(J-1) else 0
    v = if J > 1 then (j - start1)/(J-1) else 0
    (tu, tv) = (clamp(round(6u - 0.5),0,5), clamp(round(6v - 0.5),0,5))
    a  = T.alpha[tu][tv] * active
    rgb= T.rgb[tu][tv] * (c/255)
    out = a*rgb + (1-a)*current
```

(`jnp.round` is round-half-to-even, which matters at `u = 1`: `round(5.5) = 6 → clamp 5`.)

`ds == 4` special case (no texture, `J == 1`): a disc of radius `0.5` centred at
`P = round(Pw)`; `paint = |p - P|² < 0.25` → exactly the single pixel `P`.

### 4.5 Thruster glyph blit (rotated, clipped)

Reference: `fragment_shader_kinetix_thruster` (:141-165). Parameters: `S = thruster_pixel_size`,
`D = floor(S*√2)+1` (patch), anchor `A = round(w_thruster*ppud)`, rotation
`φ = thruster.rotation + parent_shape.rotation`, pre-tinted sprite `T_b` (§3.3).

```
t  = rmat(-φ) · (p - A) / S + 0.5                 # same as inv_rmat: rmat(-φ)
m  = active ∧ (0 <= t0 <= 1) ∧ (0 <= t1 <= 1)     # clip to the rotated square of side S
(tu,tv) = (clamp(round(16 t0 - 0.5 + 0.001),0,15),
           clamp(round(16 t1 - 0.5 + 0.001),0,15))
a  = T_b.alpha[tu][tv] * m
out = a*T_b.rgb[tu][tv] + (1-a)*current
```

Patch spans canvas indices `[A0 - D//2, A0 - D//2 + D - 1] × …` (D = 23/12/6 for
ds = 1/2/4, i.e. odd/even/even; the sprite can be half a pixel off-centre when `D` is even,
because `D//2` floors).

Because `rmat(-φ)` is used, the sprite rotates with `+φ` in the world/image frame.

### 4.6 What the renderer does *not* need

No capsule/radius-inflated segment, no line-with-thickness, no triangle rasteriser, no
gradient, no texture filtering, no depth. The primitive set is exactly §7.1. (The brief's
"radius inflation for capsules" has no counterpart: the only radius is the circle radius, and
the only inflation is the generous, geometry-independent tile size `M*ppud`.)

---

## 5. `inverse_renderer_common.py` — feature → `EnvState`

Purpose: invert the *symbolic* observations (§6) back into an `EnvState`, so that the pixel
renderer can be run on the reconstruction. Both symbolic renderers use these three functions;
there is no learned network involved.

Notation for the feature layouts: let

```
nr  = env_params.num_shape_roles               # 4
mpv = static_env_params.max_polygon_vertices    # 4
nmb = static_env_params.num_motor_bindings      # 4
ntb = static_env_params.num_thruster_bindings   # 2
S   = num_polygons + num_circles                # unified shape index space
```

### 5.1 `features_to_rigidbody(env_params, static, features, nshapes, is_circle)`

Input: `(nshapes, K)` rows. Common part (identical to §6.1):

| index | meaning |
|---|---|
`0:2` | position (world) |
`2:4` | velocity |
`4` | inverse_mass |
`5` | inverse_inertia |
`6` | density |
`7` | `tanh(angular_velocity / 10)` |
`8 : 8+nr` | one-hot role |
`8+nr` | `sin(rotation)` |
`9+nr` | `cos(rotation)` |
`10+nr` | friction |
`11+nr` | restitution |

Reconstruction:

```python
rotation = atan2(sin, cos);  rotation = where(rotation < 0, rotation + 2π, rotation)
angular_velocity = atanh(f[7]) * 10.0
role = argmax(f[8:8+nr])
# circle (is_circle=True):
radius   = f[12+nr]
active   = radius > 0.0
# polygon (is_circle=False):
vertices   = f[13+nr : 13+nr+2*mpv].reshape(-1, mpv, 2)
n_vertices = where(f[13+nr+2*mpv] != 0, 3, 4)          # "has_three_vertices" flag
collision_mode[...,0] = 2                              # index 0 collides with everything
active     = sum(|vertices| over the row) > 0
```
Everything else (`velocity`, `friction`, `restitution`, `inverse_*`, density) is copied
verbatim; `collision_mode = 1` elsewhere.

Note: for polygons the reconstruction deliberately does **not** re-derive a circum-radius, and
for circles a zero radius means "inactive".

### 5.2 `features_to_joint(static, env_state, joint_features, nshapes, joint_idxs_override=None)`

Row layout (width `18 + nmb` = 22 by default):

| index | meaning |
|---|---|
`0` | active (as float) |
`1` | is_fixed_joint |
`2:4` | `from_pos` (`b_relative_pos` for the first block, `a_relative_pos` for the second) |
`4:6` | `to_pos` |
`6` | `sin(rotation)` |
`7` | `cos(rotation)` |
`8` | motor_speed |
`9` | motor_power |
`10` | motor_on |
`11` | motor_has_joint_limits |
`12 : 12+nmb` | one-hot motor binding |
`12+nmb` | `sin(min_rotation) * has_limits` |
`13+nmb` | `cos(min_rotation) * has_limits` |
`14+nmb` | `sin(max_rotation) * has_limits` |
`15+nmb` | `cos(max_rotation) * has_limits` |
`16+nmb` | `(max_rotation - rotation) * has_limits` |
`17+nmb` | `(min_rotation - rotation) * has_limits` |

The reference stores **both directions** of every joint, stacked: rows `[0, J)` are
`from = b, to = a`; rows `[J, 2J)` are `from = a, to = b`; the "revolute-only" fields of a
fixed joint are zeroed (`* (1 - is_fixed_joint)`).

Reconstruction:

```python
rotation       = atan2(f[6], f[7]);  wrap into [0, 2π)
b_index, a_index = argmax(f[18+nmb : 18+nmb+S]), argmax(f[18+nmb+S : 18+nmb+2S])   # if not overridden
min_rotation   = atan2(f[12+nmb], f[13+nmb]);  max_rotation = atan2(f[14+nmb], f[15+nmb])
motor_bindings = argmax(f[12 : 12+nmb])
active         = f[0] > 0
is_fixed_joint = f[1] > 0
global_position = shape(a_index).position
                + rmat(shape(a_index).rotation) · a_relative_pos,      # zeroed if inactive
motor_speed/power = f[8], f[9];  motor_on = f[10] > 0;  motor_has_joint_limits = f[11] > 0
acc_impulse = 0, acc_r_impulse = 0
```

Note the appearance of the "extra" one-hot indices `18+nmb …`: they are appended by
`renderer_symbolic_flat._get_symbolic_features` (§6.2), not by `make_joint_features`, and the
inverse reads them from the observation. `renderer_symbolic_entity` instead supplies the
indices out of band as `obs.joint_indexes` (`joint_idxs_override`).

### 5.3 `features_to_thruster(static, env_state, thruster_features, nshapes, thruster_idxs_override=None)`

Row layout (width `6 + ntb` = 8 by default):

| index | meaning |
|---|---|
`0` | active (float) |
`1:3` | relative_position |
`3 : 3+ntb` | one-hot thruster binding |
`3+ntb` | `sin(rotation)` |
`4+ntb` | `cos(rotation)` |
`5+ntb` | power |

Reconstruction:

```python
rotation = atan2(sin, cos); wrap into [0, 2π)
global_position = parent.position + rmat(parent.rotation) · relative_position   # zeroed if inactive
object_index = thruster_idxs (from one-hot f[6+ntb : 6+ntb+S] or override)
thruster_bindings = argmax(f[3 : 3+ntb]);   active = f[0] > 0
```

### 5.4 The metric defined by the inverse renderer

There is no scalar loss in this module; the metric lives in `test/inverse_render_test.py` and is
a **round-trip pixel-equality check**:

```
obs      = make_render_pixels_rl(state)                       # reference frame
symbolic = make_render_<variant>(clip=False)(state)
state'   = make_inverse_render_<variant>(symbolic)
assert allclose(make_render_pixels_rl(state').image, obs.image)      # (rtol 1e-5, atol 1e-8)
```
plus a field-wise `compare_env_states` that masks inactive entities and compares every
remaining leaf with `jnp.allclose` (and normalises rotations into `[0, 2π)`).

So the inverse renderer is "correct" iff re-rendering the reconstructed state reproduces the
frame. Concretely this forbids: clipping to ±10 (hence `clip=False` in the test), any lossy
quantisation, and any ambiguity between `(sin,cos)` and the wrapped angle.
`example_inverse_render.py` shows the same check visually (side-by-side pixel renders at
`downscale = 1`).

---

## 6. The symbolic renderers (how they mirror the entity state)

Both build per-entity feature matrices from the same `EnvState`, and both have an inverse
(§5). `renderer_symbolic_common.py` provides the shared pieces.

### 6.1 Shared base feature vector (`_get_base_shape_features`, 12 + nr = 16 wide)

```
[ pos.x, pos.y, vel.x, vel.y, inv_mass, inv_inertia, density,
  tanh(angular_velocity/10),
  one_hot(role, nr),
  sin(rotation), cos(rotation), friction, restitution ]
```

`add_polygon_features` appends (in this order)

```
0.0 (circle flag),                       # 1
vertices flattened, mpv*2 entries,       # 10  (entries with index >= n_vertices set to -1)
(n_vertices <= 3) as 1.0/0.0             # 1
```
→ polygon width `14 + nr + 2*mpv = 26`.

`add_circle_features` appends `[radius, 1.0]` → circle width `12 + nr + 2 = 18`.

(`spaces.py` uses exactly these widths: `num_polygons*26`, `num_circles*18`.)

`make_joint_features` produces the `(2J, 18+nmb)` matrix of §5.2 plus `indexes (2J,2)` and
`mask (2J,)`; `make_thruster_features` produces `(T, 6+ntb)` plus `indexes (T,)`, `mask (T,)`.

### 6.2 Flat / padded-flat (`renderer_symbolic_flat.py`)

```python
nshapes = num_polygons + num_circles
poly   = make_polygon_features(state)[keep]   # keep = all except indices 1..num_static_fixated_polys-1
                                              #        (drops walls + ceiling, keeps floor)
circle = make_circle_features(state)
joint  = make_joint_features(state)[:J] ; joint = [joint | one_hot(from_idx, nshapes) | one_hot(to_idx, nshapes)]
thr    = make_thruster_features(state)  ; thr   = [thr  | one_hot(object_index, nshapes)]
each matrix is zeroed where its mask is False
flat   = concat(poly.flatten(), circle.flatten(), joint.flatten(), thr.flatten(), [gravity.y/10])
flat   = nan_to_num(clip(flat, -10, 10) if clip else flat)
```
widths: `(num_polygons-3)*26 + num_circles*18 + num_joints*(22+2*nshapes) +
num_thrusters*(8+nshapes) + 1` (matches `spaces.py`).

Padded variant (`padded=True`): right-pad every matrix to `max_width`, concatenate along the
entity axis, append a one-hot **object type** (`0=poly, 1=circle, 2=joint, 3=thruster`, 4
columns) and a per-row `gravity.y/10`, then clip; result `(n_entities, max_width+5)`.

`make_inverse_render_symbolic` slices `obs` back into the four matrices, calls the three
`features_to_*` functions (§5), re-inserts the three static polygons (walls/ceiling) with
`_add_walls_ceiling` **in the same slot order** `[0, 1..n_static-1, 1..]`, and finally
recomputes `collision_matrix = calculate_collision_matrix(static, joint)`.

### 6.3 Per-entity (`renderer_symbolic_entity.py`)

`EntityObservation` fields, all derived from the same `EnvState` (after `nan_to_num`):

| field | shape | content |
|---|---|---|
`polygons` | `(num_polygons, 26+1)` | §6.1 polygon features (walls included) + gravity |
`circles` | `(num_circles, 18+1)` | §6.1 circle features + gravity |
`joints` | `(2*num_joints, 22)` | §5.2 both directions |
`thrusters` | `(num_thrusters, 8)` | §5.3 |
`polygon_mask`, `circle_mask`, `joint_mask`, `thruster_mask` | `(n,)` bool | `active` |
`joint_indexes` | `(2J, 2)` | `(from, to)` unified shape indices; `(0,0)` when inactive |
`thruster_indexes` | `(T,)` | parent shape index |
`attention_mask` | `(4, S, S)` bool | see below (`None` when `ignore_attention_mask`) |

with `S = num_polygons + num_circles` (joints/thrusters are **not** in the attention mask).
The four channels, all `& val[:,None] & val[None,:]` (val = `active` of shapes):

1. `full_mask`: all-ones `S×S` (every active shape attends to every active shape).
2. `multi_hop_connected`: `~collision_matrix` (True ⇒ the pair *can* interact).
3. `one_hop_connected`: True at `[joint_indexes[:,0], joint_indexes[:,1]]` (both directions,
   since both stacked rows are set); `[0,0]` forced False.
4. `collision_manifold_mask`: True at currently-active contact pairs —
   `rect_rect_pairs` (either manifold active), `circle_rect_pairs` (circle index offset by
   `num_polygons`), `circle_circle_pairs` (offset by `num_polygons`).

`make_inverse_render_entity` reconstructs the state from the four feature matrices plus the two
index arrays (used as overrides in §5.2/§5.3), restores `collision_mode[:num_static] = 2`,
and recomputes the collision matrix.

### 6.4 "Mirroring" rules to respect

* Symbolic features are the *same numbers* the renderer uses: role → `ROLE_COLOURS` index,
  `inverse_mass == 0` → the fixated colour variant, `rotation` → `(sin, cos)`,
  `motor_on & ~is_fixed` → the joint glyph colour index, `thruster_bindings` → the thruster
  tint index. An OCaml implementation can therefore drive the visualiser from the symbolic
  observation, but note the flat variant **drops walls/ceiling and the ordering of polygons**,
  and clipping to ±10 loses information, so a visualiser should be fed `EnvState` directly.
* Both symbolic renderers are pure functions of `EnvState` (plus static params) — they are
  *not* derived from the image.

---

## 7. What an OCaml GPU-free backend needs

### 7.1 Concrete drawing primitives (this is the complete list)

```ocaml
(* A frame buffer whose indexing matches the reference: buf.(i).(j) with i = x index,
   j = y index, colours as float triples in 0..255 (or uint8 with an explicit
   "round-toward-zero at export" rule). *)
type colour = { r : float; g : float; b : float }

val clear             : canvas -> colour -> unit

(* §4.2 — convex polygon, fill + inner rim, hard mask.
   vertices: pixel-space float pairs in clockwise (y-up) order, length n = max_polygon_vertices.
   thickness: edge_thickness (may be 0 => no rim). *)
val fill_convex_polygon_edged :
  canvas -> vertices:(float * float) array -> fill:colour -> edge:colour ->
  thickness:float -> mask:bool -> unit

(* §4.3 — disc, inner rim, 1px rotation spoke. *)
val fill_disc_edged :
  canvas -> centre:(float * float) -> radius:float -> rotation:float ->
  fill:colour -> thickness:float -> mask:bool -> unit

(* §4.4 — axis-aligned sprite blit, nearest neighbour, binary alpha, tint.
   `start` = round(Pw - (J div 2)) per axis; `pixel_size` = J; texture is 6x6. *)
val blit_sprite_scaled :
  canvas -> start:(int * int) -> pixel_size:int ->
  tex:texel array array -> tint:colour -> mask:bool -> unit

(* §4.5 — rotated, clipped sprite blit, nearest neighbour, binary alpha, pre-tinted texture.
   `size` = S; texture is 16x16. *)
val blit_sprite_rotated_clipped :
  canvas -> anchor:(int * int) -> rotation:float -> size:int ->
  tex:texel array array -> mask:bool -> unit
```

Plus, for the `ds == 4` joint special case, a 1-pixel `set_pixel` (or the disc primitive with
`radius = 0.5`, `thickness = 0`, `rotation` irrelevant — but note that the disc primitive also
draws a spoke, so a dedicated `fill_disc_plain` is cleaner).

**No rounded-corner polygon primitive is needed** — the reference has hard corners; a
"rounded rect" is a *bitmap* in the joint atlas only. If an implementation offers rounded
corners, it must be able to turn them off.

Suggested internal structure: keep the reference's tile concept or, better, compute a tight
bounding box per entity (identical pixel sets, faster):

* polygon: `bbox = [min_i floor(v_px[i]) , max_i ceil(v_px[i])]` (the reference uses the
  generous `M*ppud` square centred on the body);
* disc: `centre ± (radius + 1)`;
* joint: `start = round(Pw - J div 2)`, window `[start, start + J - 1]`;
* thruster: `start = round(Pw) - D div 2`, window `[start, start + D - 1]`
  (hence the half-pixel asymmetry for even `D`).

Clamp patch positions to `>= 0` and to the canvas (JAX's `dynamic_slice` clamps; the pixel set
is unaffected because every shader tests the absolute pixel index against the geometry).

### 7.2 Per-pixel effects that cannot be expressed by generic 2D primitives

Everything needed is expressible, but these details must not be "cleaned up":

1. **Inner-aligned rims measured by signed distance**, not stroked centrelines. A stroke
   primitive with a *centred* stroke is wrong. A polygon whose width is `< 2*thickness`
   becomes entirely black instead of showing a fill.
2. **Hard threshold, no coverage/AA.** Any primitive that supersamples or blends at edges
   changes the observation. Tests must be exactly `d <= 0`, `dist <= r`, `dist > r - t`,
   `|cross| < 1`.
3. **Binary-alpha nearest-neighbour sprite sampling at a formula-defined texel index**
   (`round(6u - 0.5)`, `round(16t - 0.5 + 0.001)`, with clamping and round-half-to-even).
   A generic "scale/rotate an image" routine with bilinear filtering or a different rounding
   rule cannot reproduce it.
4. **The rotated square clip of the thruster** (`0 <= t <= 1` after `rmat(-φ)`), which is a
   *rotated* rectangular mask, not an axis-aligned one; it also means a thruster is
   *dimensioned in world units by `S/ppud`*, independent of `power` or `active`.
5. **The circle rotation spoke** (`|cross(C-p, n)| < 1 ∧ dot(n, p-C) <= 0`): a
   distance-based digital line, not Bresenham; it survives `edge_thickness = 0`.
6. **Divergence-by-NaN**: a degenerate polygon (two coincident vertices) draws *nothing*
   because `0/0 = NaN` fails the inside test. Replicating this "quirk" matters for
   inactive/partially-filled arrays. (An OCaml `float` gives the same NaN semantics; just
   don't special-case zero-length edges.)
7. Ordering: strictly painter's order per entity index; an entity with `active = false` draws
   nothing but still costs its tile.

### 7.3 Numerics

The reference is `float32` end-to-end. Use `float32` (or careful `float64`) and the same
comparison directions; boundary pixels (a vertex exactly on a pixel, `y = 0.4*ppud`) flip
under different precision. Nothing in the reference requires bit-exact equality across
implementations — the acceptance test is `allclose` between two renders made by the *same*
renderer (§5.4) — but visual diffs show up as 1-px edge changes if precision/rounding differ.

---

## 8. Reference algorithm (exact pseudocode for one frame)

```
render(state):
  ppud = pixels_per_unit / downscale                     # integer division
  Nx, Ny = screen_dim[0]/downscale, screen_dim[1]/downscale
  pad  = max_shape_size * ppud
  canvas = float32[Nx + 2*pad][Ny + 2*pad] = (255,255,255)
  P(w) = (w + max_shape_size) * ppud                     # world -> canvas px

  # 1. floor
  quad = P(polygon.position[0] + polygon.vertices[0])     # (4,2)
  draw_ngon(canvas, quad, fill = colour_of(polygon_shape_roles[0], 0),
            edge = black, t = edge_thickness, mask = true)

  # 2. polygons
  for i in 0 .. num_polygons-1:
      V = [ P(polygon.position[i] + rmat(polygon.rotation[i]) @ polygon.vertices[i][k]) for k in 0..3 ]
      tile = int32(P(polygon.position[i] - max_shape_size/2))     # x, y
      draw_ngon(canvas, V, fill = colour_of(polygon_shape_roles[i], polygon.inverse_mass[i]),
                edge = black, t = edge_thickness,
                mask = polygon.active[i] and i >= num_static_fixated_polys)

  # 3. circles
  for i in 0 .. num_circles-1:
      C  = P(circle.position[i]);  r = circle.radius[i] * ppud
      draw_disc(canvas, C, r, circle.rotation[i],
                fill = colour_of(circle_shape_roles[i], circle.inverse_mass[i]),
                t = edge_thickness, mask = circle.active[i])

  # 4. joints
  J = ceil((6 / downscale) * pixels_per_unit / 100)
  for i in 0 .. num_joints-1:
      c   = JOINT_COLOURS[(motor_bindings[i]+1) * (joint.motor_on[i] and not joint.is_fixed_joint[i])]
      anc = round(P(joint.global_position[i]))
      if J == 1: set_pixel(canvas, anc, c) if joint.active[i]        # ds == 4 path
      else:      blit_scaled(canvas, start = anc - (J div 2), J,
                             tex = if joint.is_fixed_joint[i] then FJOINT else RJOINT,
                             tint = c, mask = joint.active[i])
                 # NB: the reference rounds *after* subtracting: round(P - J div 2)

  # 5. thrusters
  S = ceil((16 / downscale) * pixels_per_unit / 100);  D = int(S * sqrt(2)) + 1
  for i in 0 .. num_thrusters-1:
      phi = thruster.rotation[i] + shape(thruster.object_index[i]).rotation
      T   = tint(THRUSTER16, JOINT_COLOURS[thruster_bindings[i]+1])   # rgb[:, 0..8] *= c/255
      blit_rotated(canvas, anchor = round(P(thruster.global_position[i])), start = anchor - (D div 2),
                   phi, S, T, mask = thruster.active[i])

  return canvas[pad .. pad+Nx-1][pad .. pad+Ny-1]          # (Nx, Ny, 3)
```

with

```
colour_of(role, inv_mass) = if inv_mass == 0 then (if role == 0 then (80,80,80) else 0.5*ROLE_COLOURS[role])
                            else ROLE_COLOURS[role]
```

---

## 9. Acceptance checks for the port

1. Defaults (`500×500`, `ppu=100`, `ds=4`): output `125×125×3`, all-white background, no
   polygon outlines (`edge_thickness = 0`), joints are single pixels.
2. `ds=1`: output `500×500×3`, `edge_thickness = 2` (black inner rims), 6×6 joint sprites,
   16×16 thrusters in 23×23 tiles.
3. Default scene: the floor band occupies the bottom `0.4*ppud` rows (`≈10` rows at `ds=4`,
   `≈20` at `ds=2`, `≈40` at `ds=1`) in `(80,80,80)`. At `ds=1`/`ds=2` the topmost
   `edge_thickness` rows of that band are black (rows `≈38..40` at `ds=1`), because the top
   edge of the slab sits exactly on a pixel boundary (`y = 0.4`, `0.4*100 = 40`) and boundary
   pixels count as inside. Float32 rounding of `-4.80000019 + 5.19999981` decides whether the
   edge row is `39` or `40`. Walls/ceiling must be invisible.
4. Every dynamic role-0 body is `(160,160,160)`; fixated role-0 bodies `(80,80,80)`; role 1
   `(0,204,0)`, role 2 `(0,102,204)`, role 3 `(255,102,102)`; a fixated role-1/2/3 body is
   exactly half of those.
5. A circle always shows a 1-px black radial spoke pointing along its local `+y`.
6. A revolute joint with `motor_on = false` is white; with `motor_on = true` it takes
   `JOINT_COLOURS[binding+1]`; a fixed joint is always white and square-ish.
7. A thruster's icon points along `(cos φ, sin φ)` with `φ = thruster.rotation + parent.rotation`.
8. Round-trip (§5.4) still holds if the port also implements the symbolic observations.
9. Byte-for-byte vs. a Python reference frame: expect exact equality except at float
   boundaries; a diff of >1 % of pixels indicates a mapping/rounding error.

---

## 10. Quirks and discrepancies worth knowing (replicate or document deliberately)

1. **Triangles are drawn as rectangles.** The polygon pass feeds all `max_polygon_vertices`
   (= 4) vertices to the 4-gon shader and never looks at `n_vertices`. In the UED sampler a
   3-vertex polygon keeps the 4th rectangle corner in `vertices[3]`, so a "triangle" body is
   *rendered* as the full rectangle while its *physics* uses only 3 corners. Triangles are off
   by default (`UEDParams.generate_triangles = False`) and no shipped level in
   `kinetix/levels/**` has `n_vertices == 3`, so this is latent. A reimplementation should
   decide explicitly: honour `n_vertices` (correct, diverges from the reference) or replicate
   (pixel-identical). Recommend replicating by default with a flag.
2. `_get_colour`'s second parameter is named `inverse_inertia` but call sites pass
   `inverse_mass`.
3. The floor quad ignores `polygon[0].rotation` (no `rmat` applied).
4. `edge_thickness = 0` at the default `downscale = 4` removes all outlines, and the joint
   glyph degenerates to one pixel — the default observation is much blunter than the `ds=1`
   rendering used in examples/figures.
5. `alpha // 255` in `load_texture` discards partially transparent texels (the thruster's
   orange flame) and all edge anti-aliasing of the atlas.
6. The thruster tint applies to `dim 0` indices `0..8` *after* the `rot90(k=3)`, i.e. to the
   sprite's *left/body* half, not to the cone.
7. `JOINT_COLOURS` has 5 entries with misleading comments (`[255,255,255]  # yellow`);
   `num_motor_bindings` must be `<= 4` for the indexing `(binding+1)` to stay in range
   (JAX clamps out-of-range indices instead of erroring).
8. Inactive pads are still rendered: `num_joints`/`num_thrusters` tiles are visited even when
   `active` is false (they cost time but draw nothing because the mask kills them).
9. `render_pixels` output is *not* cropped/rounded to bytes; conversion happens at export
   (truncation).
