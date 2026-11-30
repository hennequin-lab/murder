(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let image_size spec =
  let w, h = spec.Spec.screen in
  let d = spec.Spec.downscale in
  w / d, h / d

let pixels_per_unit spec = spec.Spec.pixels_per_unit / spec.Spec.downscale

let world_to_pixel spec x y =
  let s = Float.of_int (pixels_per_unit spec) in
  x *. s, y *. s

let pixel_to_world spec i j =
  let s = Float.of_int (pixels_per_unit spec) in
  i /. s, j /. s

let cost spec =
  let w, h = image_size spec in
  w * h * (3 + Spec.num_shapes spec)

(* The reference blits a 6 x 6 dot and a 16 x 16 triangle from an atlas, at the
   raster's own resolution: the glyphs do not grow with [pixels_per_unit], and
   neither do these, or a still at [downscale = 1] would be all glyph. *)
let joint_radius _spec = 3.
let thruster_size _spec = 8.

(* The palette is a host module and a render may not read tensor data, so the
   rows a shape indexes are built once per frame from it and placed beside the
   world. [rgb] is a colour in the [0;1] the image holds, which is what
   {!Palette.normalize} gives; {!Palette.to_array} keeps the reference's 0–255
   scale. *)
let rgb c =
  let r, g, b = Palette.normalize c in
  [| r; g; b |]

(* [colour_table dt count row] is the [count] colours [row 0], [row 1], … at
   [dt]. *)
let colour_table dt count row =
  Nx.create
    dt
    [| count; 3 |]
    (Array.concat (Array.to_list (Array.init count (fun i -> rgb (row i)))))

let one_colour dt c = Nx.create dt [| 3 |] (rgb c)

(* A shape contributes a [w;h] coverage in [0;1]: one well inside, zero well
   outside, a one-pixel ramp across the boundary. The ramp is a departure from
   the reference, which steps; a body that creeps a fraction of a pixel a step
   otherwise switches whole pixels on and off, and an image observation that
   jitters is harder to learn from. *)

(* [coverage ~antialias ramp] is the coverage of a boundary whose signed
   distance [d], in pixels and positive outside, has been turned into the
   *ramp* [0.5 − d] first: the ramp leaves [0;1] on both sides and {!cover}
   clamps what it composites, so the two need not be separated by another pass
   over the grid, and a minimum over a polygon's edges commutes with a monotone
   clamp, so nothing downstream can tell. *)
let coverage ~antialias ramp =
  if antialias then ramp else Vec2.indicator ramp (Nx.greater_equal_s ramp 0.5)

(* [convex_coverage ~antialias ~ppu ~xs ~ys vertices] is the coverage of the
   convex polygon [vertices], [[k;2]] in world units and clockwise in a y-up
   frame, so that a pixel is inside where every edge's cross product
   [(next - v) × (p - v)] is negative.

   The coverage is the tightest of the polygon's half-planes, so the minimum
   over its edges is its signed distance: this one routine serves a triangle, a
   quad and the indexed floor alike.

   The half-plane is written as the affine function [a·py − b·px + c] in *pixel*
   units, its coefficients built once per edge in [[k]] and the [ppu] scale
   folded into them. It is separable — [a·py] is a function of the row and
   [c − b·px] of the column — so the grid is touched once, by the subtraction
   that meets the two, where the literal transcription of the cross product
   writes it six times.

   An edge that constrains nothing — unused vertex slots past [n_vertices], a
   degenerate shape, a zero-length edge, which the reference leaves in the
   array — gets [c] pushed to a large number instead of a mask applied after
   the fact. Its distance is then far outside the picture and its coverage is
   zero, so the mask costs one operation per edge rather than one per pixel.

   [xs] is [[w;1]] and [ys] is [[1;h]], the world coordinates the pixel indices
   sample. *)
let convex_coverage ~antialias ~ppu ~xs ~ys ?n_vertices vertices =
  let count = (Nx.shape vertices).(0) in
  let next = Nx.roll ~axis:0 (-1) vertices in
  let edge = Nx.sub next vertices in
  let ex = Vec2.x edge
  and ey = Vec2.y edge in
  let vx = Vec2.x vertices
  and vy = Vec2.y vertices in
  let length = Vec2.norm edge in
  (* The coefficients: [a = ex/|e|·ppu], [b = ey/|e|·ppu] and
     [c = (ey·vx − ex·vy)/|e|·ppu]. A zero-length edge divides by one and has
     zero coefficients, which is harmless because [c] is overridden below. *)
  let scale = Nx.mul_s (Nx.div (Nx.ones_like length) (Vec2.zero_to_one length)) ppu in
  let a = Nx.mul ex scale
  and b = Nx.mul ey scale
  and c = Nx.mul scale (Nx.sub (Nx.mul ey vx) (Nx.mul ex vy)) in
  let constrains =
    match n_vertices with
    | None -> Nx.greater_s length 0.
    | Some n ->
      let index = Nx.arange_at (Nx.beside vertices) Nx.int32 0 count 1 in
      Nx.logical_and
        (Nx.greater_s length 0.)
        (Nx.logical_and (Nx.less index n) (Nx.greater_equal_s n 3l))
  in
  (* Far outside any picture a capacity can hold: [ppu] is at most a few
     hundred and the coordinate at most a grid width. *)
  let far = Nx.add_s (Nx.mul_s c 0.) 1e6 in
  let c = Nx.where constrains c far in
  (* The half-plane is separable: [a·py] depends on the row only and
     [c − b·px] on the column only, so the ramp [0.5 − (a·py + c − b·px)] is a
     row term and a column term that meet in one subtraction over the grid:
     [[w;h;k] is written once, and no pass builds the distance and then ramps
     it.

     The edge axis is *last* so that the minimum that turns the half-planes
     into one coverage reads along a contiguous axis: the same reduction over a
     leading edge axis would walk the grid [k] times with a stride of an image. *)
  let per_edge = Nx.unsqueeze ~axes:[ 0; 1 ] in
  let from_rows = Nx.rsub_s 0.5 (Nx.mul (per_edge a) (Nx.unsqueeze ~axes:[ -1 ] ys)) in
  let from_columns =
    Nx.sub (per_edge c) (Nx.mul (per_edge b) (Nx.unsqueeze ~axes:[ -1 ] xs))
  in
  Nx.min ~axes:[ -1 ] (coverage ~antialias (Nx.sub from_rows from_columns))

(* [disc_coverage ~antialias ~ppu ~xs ~ys ~centre ~radius] is the coverage of a
   disc of [radius] world units at [centre], [[2]].

   The distance is separable before the root: [(x − cx)²] is [[w;1]] and
   [(y − cy)²] is [[1;h]], so the two meet in one pass over the grid and the
   root is the only other. Materialising the [[w;h;2]] offset instead — which is
   what the obvious transcription does, and what this did — writes the grid
   four times before the square root, and a joint's dot is then the most
   expensive thing in the picture. *)
let disc_coverage ~antialias ~ppu ~xs ~ys ~centre ~radius =
  let dx = Nx.mul_s (Nx.sub xs (Vec2.x centre)) ppu in
  let dy = Nx.mul_s (Nx.sub ys (Vec2.y centre)) ppu in
  let distance = Nx.sqrt (Nx.add (Nx.square dx) (Nx.square dy)) in
  coverage ~antialias (Nx.sub (Nx.add_s (Nx.mul_s radius ppu) 0.5) distance)

(* The rotation spoke of a circle: a quad one pixel wide from the centre to the
   rim along the body's x axis. It is a convex polygon so that it goes through
   the same half-plane routine as a body, and it is drawn after the disc at 0.6
   of the body's colour — the reference draws it black; either way the spoke is
   how a reader sees the disc turn. Its four corners are clockwise. *)
let spoke_quad ~ppu ~centre ~radius ~rotation =
  let half = 0.5 /. ppu in
  let dir_x = Nx.cos rotation
  and dir_y = Nx.sin rotation in
  let perp_x = Nx.neg dir_y
  and perp_y = dir_x in
  let centre_x = Vec2.x centre
  and centre_y = Vec2.y centre in
  let tip_x = Nx.add centre_x (Nx.mul radius dir_x) in
  let tip_y = Nx.add centre_y (Nx.mul radius dir_y) in
  let corner x y side =
    Vec2.of_xy
      (Nx.add x (Nx.mul_s perp_x (half *. side)))
      (Nx.add y (Nx.mul_s perp_y (half *. side)))
  in
  Nx.stack
    ~axis:0
    [ corner centre_x centre_y (-1.)
    ; corner centre_x centre_y 1.
    ; corner tip_x tip_y 1.
    ; corner tip_x tip_y (-1.)
    ]

(* The thruster glyph: a triangle of [size] pixels at the nozzle, pointing the
   way the thruster pushes — its rotation, which is already the parent body's
   plus its own. The base is [size / 2] behind the anchor and [size / 3] to
   either side of it; the corners are clockwise for {!convex_coverage}. *)
let thruster_triangle ~ppu ~anchor ~rotation ~size =
  let half = size /. 2. /. ppu in
  let third = size /. 3. /. ppu in
  let dir_x = Nx.cos rotation
  and dir_y = Nx.sin rotation in
  let perp_x = Nx.neg dir_y
  and perp_y = dir_x in
  let anchor_x = Vec2.x anchor
  and anchor_y = Vec2.y anchor in
  let apex =
    Vec2.of_xy
      (Nx.add anchor_x (Nx.mul_s dir_x half))
      (Nx.add anchor_y (Nx.mul_s dir_y half))
  in
  let base_x = Nx.sub anchor_x (Nx.mul_s dir_x half)
  and base_y = Nx.sub anchor_y (Nx.mul_s dir_y half) in
  let base side =
    Vec2.of_xy
      (Nx.add base_x (Nx.mul_s perp_x (third *. side)))
      (Nx.add base_y (Nx.mul_s perp_y (third *. side)))
  in
  Nx.stack ~axis:0 [ apex; base (-1.); base 1. ]

(* [cover img cov colour] composites [colour] over [img] through the coverage
   [cov], each with the axis the other lacks: [cov] is [[w;h]], [colour] is
   [[3]], [img] is [[w;h;3]]. *)
let cover img cov colour =
  Nx.lerp img colour (Nx.unsqueeze ~axes:[ -1 ] (Nx.clamp ~min:0. ~max:1. cov))

let render : type s d. ?antialias:bool -> Spec.t -> (s, d) State.s -> (float, s, d) Nx.t =
  fun ?(antialias = true) spec t ->
  let ppu = Float.of_int (pixels_per_unit spec) in
  let width, height = image_size spec in
  let dt = Nx.dtype t.State.gravity in
  let at = Nx.beside t.State.gravity in
  let gather table index = Nx.take ~axis:0 (Nx.cast Nx.int64 index) table in
  let role_colours = Nx.place at (colour_table dt Palette.num_roles Palette.of_role) in
  let fixated_colour = Nx.place at (one_colour dt Palette.fixated) in
  let joint_colours =
    Nx.place
      at
      (colour_table dt (spec.Spec.num_motor_bindings + 1) (fun row ->
         Palette.joint (row - 1)))
  in
  let thruster_colours =
    Nx.place at (colour_table dt spec.Spec.num_thruster_bindings Palette.thruster)
  in
  (* The world coordinate of pixel [(i, j)] is [(i / ppu, j / ppu)]: the index,
     not the centre, which is the reference's choice and what makes
     {!pixel_to_world} its exact inverse. *)
  let xs = Nx.unsqueeze ~axes:[ 1 ] (Nx.div_s (Nx.arange_at at dt 0 width 1) ppu) in
  let ys = Nx.unsqueeze ~axes:[ 0 ] (Nx.div_s (Nx.arange_at at dt 0 height 1) ppu) in
  (* The colour of a body: [Palette.of_shape] on the device. A fixated body is
     level geometry — grey at role 0 and half its role's colour otherwise — and
     the test is the engine's own, inverse mass exactly zero. *)
  let shape_colour ~role ~inverse_mass =
    let base = gather role_colours role in
    let fixated = Nx.where (Nx.equal_s role 0l) fixated_colour (Nx.mul_s base 0.5) in
    Nx.where (Nx.equal_s inverse_mass 0.) fixated base
  in
  (* A shape's own row of a slot array, two ways: [slot] at a host index, which
     is the floor's, and [row] at a *data* index, which is the scan's trip — a
     zero-dimensional gather, so the result has the element's shape and the
     per-shape routines below are written once for both. *)
  let slot x k = Nx.get [ k ] x in
  let row x k = Nx.take ~axis:0 k x in
  (* The floor is slot 0: drawn whether or not it is active, and — as in the
     reference — with its rotation ignored. The next [num_static_fixated - 1]
     slots are the walls and the ceiling: they lie outside the picture's box,
     which the reference relies on rather than masking them out, so they are
     skipped here. *)
  let draw_floor img =
    let vertices =
      Nx.add (slot t.State.polygon.vertices 0) (slot t.State.polygon.position 0)
    in
    let cov =
      convex_coverage
        ~antialias
        ~ppu
        ~xs
        ~ys
        ~n_vertices:(slot t.State.polygon.n_vertices 0)
        vertices
    in
    let colour =
      shape_colour
        ~role:(slot t.State.role.polygon 0)
        ~inverse_mass:(Nx.scalar_at at dt 0.)
    in
    cover img cov colour
  in
  let draw_polygon img k =
    let vertices = row t.State.polygon.vertices k in
    let world =
      Nx.add
        (Vec2.rot (row t.State.polygon.rotation k) vertices)
        (row t.State.polygon.position k)
    in
    let cov =
      convex_coverage
        ~antialias
        ~ppu
        ~xs
        ~ys
        ~n_vertices:(row t.State.polygon.n_vertices k)
        world
    in
    let colour =
      shape_colour
        ~role:(row t.State.role.polygon k)
        ~inverse_mass:(row t.State.polygon.inverse_mass k)
    in
    cover img (Nx.mul cov (row t.State.polygon.active k)) colour
  in
  let draw_circle img k =
    let centre = row t.State.circle.position k in
    let radius = row t.State.circle.radius k in
    let rotation = row t.State.circle.rotation k in
    let active = row t.State.circle.active k in
    let colour =
      shape_colour
        ~role:(row t.State.role.circle k)
        ~inverse_mass:(row t.State.circle.inverse_mass k)
    in
    let disc = disc_coverage ~antialias ~ppu ~xs ~ys ~centre ~radius in
    let img = cover img (Nx.mul disc active) colour in
    let spoke = spoke_quad ~ppu ~centre ~radius ~rotation in
    let cov = convex_coverage ~antialias ~ppu ~xs ~ys spoke in
    cover img (Nx.mul cov active) (Nx.mul_s colour 0.6)
  in
  let joint_extent = Nx.scalar_at at dt (joint_radius spec /. ppu) in
  let draw_joint img k =
    let centre = row t.State.joint.global_position k in
    (* The row of [Palette.joint]: 0, white, for a fixed joint or one whose
       motor is off, else the motor channel plus one. *)
    let binding = row t.State.binding.motor k in
    let driving =
      Nx.logical_and
        (Nx.greater_s (row t.State.joint.motor_on k) 0.)
        (Nx.less_s (row t.State.joint.is_fixed k) 0.5)
    in
    let colour_index = Nx.mul (Nx.add_s binding 1l) (Nx.cast Nx.int32 driving) in
    let cov =
      Nx.mul
        (disc_coverage ~antialias ~ppu ~xs ~ys ~centre ~radius:joint_extent)
        (row t.State.joint.active k)
    in
    cover img cov (gather joint_colours colour_index)
  in
  let shape_rotations =
    Nx.concatenate ~axis:0 [ t.State.polygon.rotation; t.State.circle.rotation ]
  in
  let draw_thruster img k =
    let anchor = row t.State.thruster.global_position k in
    let rotation =
      Nx.add
        (row t.State.thruster.rotation k)
        (gather shape_rotations (row t.State.thruster.object_index k))
    in
    let triangle = thruster_triangle ~ppu ~anchor ~rotation ~size:(thruster_size spec) in
    let cov =
      Nx.mul
        (convex_coverage ~antialias ~ppu ~xs ~ys triangle)
        (row t.State.thruster.active k)
    in
    cover img cov (gather thruster_colours (row t.State.binding.thruster k))
  in
  (* Painter's order: background, floor, bodies, circles, joints, thrusters.
     The floor is one stage; each of the other kinds is a {!Rune.scan} over its
     slots, the carry being the image and the trip's row the slot index. An
     inactive slot draws nothing because its 0/1 active flag multiplies its
     coverage, not because a branch skips it — the scan visits every slot the
     capacity has, which is what keeps the program's shape a property of the
     capacity rather than of the world. *)
  let over from count draw img =
    if count <= 0
    then img
    else (
      let rows = Nx.arange_at at Nx.int64 from (from + count) 1 in
      let img, () =
        Rune.scan
          Nx.Ptree.tensor
          Nx.Ptree.tensor
          Nx.Ptree.unit
          (fun img (k : d Nx.int64_t) -> draw img k, ())
          ~init:img
          rows
      in
      img)
  in
  let background = Nx.place at (one_colour dt Palette.background) in
  let img = Nx.broadcast_to [| width; height; 3 |] background in
  let img = draw_floor img in
  let img =
    over
      spec.Spec.num_static_fixated
      (spec.Spec.num_polygons - spec.Spec.num_static_fixated)
      draw_polygon
      img
  in
  let img = over 0 spec.Spec.num_circles draw_circle img in
  let img = over 0 spec.Spec.num_joints draw_joint img in
  let img = over 0 spec.Spec.num_thrusters draw_thruster img in
  img
