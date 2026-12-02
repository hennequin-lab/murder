(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The renderer: a world to pixels, as a tensor program.

    This module is the one renderer in the package. It produces the pixel
    observation a vision policy sees, the still a figure puts in a paper, and
    the frame the window blits — one drawing semantics for all three, so they
    cannot drift apart and a picture of a level is evidence about what a model
    was trained on.

    {b Why it is a tensor program.} A pixel-based training run needs an image
    per environment step per world in the batch. Anything that walks a scene
    graph on the host, allocates a picture per world and copies it back costs
    more than the physics it illustrates: the reference's renderer is built the
    same way as this one, as shapes composited on a fixed pixel grid by
    `vmap`-ed tensor operations, and it is fast for exactly that reason. So is
    this: the grid is a constant of the capacity, every stage is an elementwise
    or reduction kernel over `[height; width]`, and the whole thing composes
    with {!Rune.jit} and {!Rune.vmap} — a batch of worlds is one kernel, and a
    step's observation does not leave the device.

    {b Two conventions that surprise a reader}, both the reference's:

    - the image is indexed [[x];[y];[channel]], so the *last* axis is the
      colour and the second-to-last is the world's [y]. A viewer wants
      [transpose (1, 0, 2)] and a flipped [y]; {!Kinetix_render.Png} does it.
      Nothing in the training path needs to, and a transpose per step would be
      a real cost;
    - world [(0, 0)] is the image's *corner*, and one world unit is
      [pixels_per_unit / downscale] pixels — an integer, because the reference
      divides in integers and a half-pixel offset would move every shape. With
      the defaults the picture covers [[0; 5] × [0; 5]] world units, which is
      also the box the samplers draw in ({!Kinetix.Sample.floor_extent}). *)

(** [image_size spec] is [(width / downscale, height / downscale)], the extent
    of the first two axes of {!render}: [125 × 125] at the default capacity, and
    [500 × 500] at a downscale of one.

    A still or a movie uses a spec with the downscale it wants — the renderer
    has one resolution and it is the spec's, so a figure cannot disagree with a
    training observation about what a pixel means. *)
val image_size : Spec.t -> int * int

(** [pixels_per_unit spec] is [spec.pixels_per_unit / spec.downscale], an
    integer division: 25 at a downscale of four, 100 at one. *)
val pixels_per_unit : Spec.t -> int

(** [world_to_pixel spec x y] is [(x × ppu, y × ppu)], with no offset: the
    reference pads its canvas and then crops, and the padding cancels. A point
    outside the grid is clipped by the grid, not by this function. *)
val world_to_pixel : Spec.t -> float -> float -> float * float

(** [pixel_to_world spec i j] is the world point pixel [(i, j)] samples,
    [(i / ppu, j / ppu)]. The sample point is the integer index, not the pixel
    centre — the reference's choice, kept because it makes this exact and not
    offset by half a pixel. It is what an inverse renderer needs. *)
val pixel_to_world : Spec.t -> float -> float -> float * float

(** [cost spec] is the number of shape-pixel coverage evaluations one frame
    runs, [image_width × image_height × (3 + num_shapes)], which is the term
    that dominates a pixel step. At the defaults that is 15 625 × 19 ≈ 300
    thousand, which is small next to the physics of a full capacity world and
    large next to an empty one.

    It is exposed so that a benchmark can state what it measured in the units
    the implementation is actually spent in, and so that a test can assert that
    a change did not double the work. *)
val cost : Spec.t -> int

(** [render spec t] is the image of [t], shape [[image_size spec; 3]], values in
    [[0;1]].

    {b What is drawn, in painter's order} — later overwrites earlier, and the
    order is the reference's:

    1. the background, white;
    2. the floor, from polygon slot [0], with its rotation ignored;
    3. every active polygon but the walls and the ceiling (slots [1] to
    [num_static_fixated - 1]), as a convex polygon inflated by its [radius];
    4. every active circle, with a one-pixel spoke showing its rotation;
    5. every active joint, as a dot at the joint's world position;
    6. every active thruster, as a small triangle pointing the way it pushes.

    The walls and the ceiling are not drawn: they are outside the picture's box
    by construction, and the reference relies on that rather than on a mask.

    A body's colour is its role's ({!Palette}); a fixated body takes the grey of
    level geometry, at half brightness when its role is not zero. A joint's
    colour is the 0/1/2/… tints of {!Palette.joint} and a thruster's the same
    palette offset by one, so an agent's action can be read off a frame.

    {b Compositing.} Each shape contributes a coverage in [[0;1]] over the grid
    — inside, outside, or on the boundary — and the frame is a sequence of alpha
    composites, one per shape, in the order above. There is no depth buffer and
    nothing is sorted by proximity: a 2-D world that is drawn in slot order is
    exactly as ambiguous as the reference is, and that is what a level author
    sees.

    {b What it costs.} One pass over the grid per shape, and that is a design
    constraint, not an observation: a pixel's world point is a row term and a
    column term that meet in a single subtraction, a disc's distance is two such
    terms and a root, and an edge that constrains nothing is a large offset
    rather than a mask applied afterwards. The loop over shapes is a
    {!Rune.scan} whose carry is the image, so nothing is unrolled into the
    program and a batch of worlds renders with one program.

    [antialias] defaults to [true] and smooths a shape's boundary over one
    pixel, which is a departure from the reference (it has none) taken for a
    reason: a body moving a fraction of a pixel a step otherwise switches whole
    pixels on and off, and an image observation that jitters is harder to learn
    from. Pass [antialias:false] for the reference's hard edges, which is what a
    parity check against a recorded frame would need. *)
val render : ?antialias:bool -> Spec.t -> ('s, 'd) State.s -> (float, 's, 'd) Nx.t

(** {1:pixel kinds}

    A joint and a thruster are small glyphs. They are drawn from their geometry
    rather than from an atlas — a dot, a triangle — because the reference's
    atlas is three 6×6 and 16×16 bitmaps and carrying them would be three
    constants and no fidelity that a policy can use. *)

(** [joint_radius spec] is the radius, in pixels, of a joint's dot: [3], which
    is the half-side of the 6 x 6 glyph the reference blits from its atlas. A
    glyph is a fixed number of pixels, not a number of world units, so it does
    not grow with [pixels_per_unit] — a still at a downscale of one would
    otherwise be all glyph and no level. *)
val joint_radius : Spec.t -> float

(** [thruster_size spec] is the side, in pixels, of a thruster's triangle: [8],
    the half-side of the reference's 16 x 16 glyph, on the same rule. *)
val thruster_size : Spec.t -> float
