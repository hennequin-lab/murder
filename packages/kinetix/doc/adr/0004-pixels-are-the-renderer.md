# 4. The pixel rasteriser is the only renderer

Status: accepted (design pass).

## Context

Two kinds of picture are wanted from a Kinetix world:

- the **pixel observation** a vision policy is trained on: one image per world
  per environment step, for a batch of hundreds, produced on the device;
- the **picture a human looks at**: a still in a paper, a frame in a window.

The obvious arrangement is two backends — a fast tensor renderer for training
and a comfortable scene-graph renderer (a camera, primitives, a painter's
algorithm) for people. That is what the first draft of this plan had: `Pixel`
for training, and a `Scene` IR drawn through `geom.viz`/`hugin` for stills.

## Decision

One renderer. `Kinetix.Pixel.render` composites the world over a fixed pixel
grid as a tensor program, and everything that draws a world uses it:

- the pixel observation is `Pixel.render` straight into the batch — no host
  round trip, no copy;
- a still is `Pixel.render` at a spec whose `downscale` is 1 (500 × 500 rather
  than 125 × 125), encoded by `kinetix_render.Png`;
- a window frame is `Pixel.render` uploaded as one texture by
  `kinetix_render.Window`, with `Overlay`'s debug marks drawn over it.

Nothing on the pixel path takes a graphics dependency: no `geom.viz`, no
`hugin`. The window does use `raylib` — one texture upload per frame — and it is
the only place in the package that touches a display.

## Why

1. **Cost.** A painter's algorithm over host-side primitives costs a host round
   trip and tens of milliseconds per frame. At hundreds of worlds per training
   step, that is the whole budget. The rasteriser's cost is stated
   (`Pixel.cost`): pixels × shapes, elementwise, one kernel for the batch.
2. **One semantics.** Two renderers drift. A level that looks one way in a
   figure and another way to the model is a debugging trap, and the first thing
   anyone does after a suspicious result is compare the two. With one renderer,
   a picture *is* evidence about the training input.
3. **The overlays were the only real argument for a scene graph**, and they are
   the wrong thing to have in the training path: a policy must not see contact
   points or a goal-distance label. They belong to the window, they are host
   data, and they are cheap because a human looks at one world at a time.

## Consequences

- Vector output (SVG/PDF) is gone. A figure is a PNG at `downscale = 1`; if a
  journal ever needs vector, that is a new backend over `Pixel`'s coverage
  functions, not a second renderer.
- The glyphs are derived (a dot, a triangle) rather than blitted from the
  reference's 6×6 and 16×16 atlas bitmaps, and boundaries are anti-aliased by
  default where the reference has hard edges. `render ~antialias:false` is the
  reference's picture, and it is what a parity check would use.
- PNG compression is ours too: `Png` writes stored (uncompressed) deflate
  blocks. A still is about three times the size it would be with zlib; a figure
  or a README image does not care, and a dependency for file size would.
