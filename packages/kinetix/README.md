# kinetix — Kinetix environments, renderer and metrics on the Raven stack

`kinetix` is a 2-D rigid-body world and the environments built on it: the level
format, the engine, the observation and action encodings, the reward, a pixel
renderer fast enough to train from, and the numbers an evaluation reports. It is
a port of [FLAIROx/Kinetix](https://github.com/FlairOx/Kinetix) and of the engine
it embeds, [Jax2D](https://github.com/MichaelTMatthews/Jax2D), to OCaml on
`nx`/`rune`. There is no Python anywhere in the build or the run.

**Status: M1–M9 implemented.** A level file reads and writes back byte for byte,
the engine steps and differentiates, the pixel renderer draws, the environment
runs episodes, `Rollout` steps an environment carry and a recurrent policy
together inside one `Rune.scan`, and both samplers produce playable levels.
`./dev check` is green and the package's suite is 89 tests over 18 suites, from
the closed-form contact table and central-difference corpus to a still of each
level set compared byte for byte with a committed PNG. At the largest capacity a compiled step costs 0.74–0.91 ms
and a compiled frame 0.84–0.89 ms — a frame is 0.93–1.20 of a step, inside the
budget — and each compiles in well under a second, the solver's sweeps, the
joint and contact slots and every stage of the renderer being `Rune.scan`s
rather than loops unrolled into the graph. Batched, it is the device that pays: on one
core, 64 worlds cost 177 µs a step-world and 774 µs with an image (5 533
step-worlds/s, 1 222 images/s); on a Radeon AI PRO R9700 at 256 worlds, **64 µs
and 85 µs — 15 500 step-worlds/s and 11 700 images/s**, which is the throughput
`doc/plan.md` §3a budgets, met on the device and nowhere on the host. A
compiled 16-tangent SOFO sketch over a 50-step, 64-world RNN rollout runs in
398 ms on the same card (124 µs/step-world, agreeing with the host to `6e-7`
relative). [`doc/differentiable.md`](doc/differentiable.md) has the
differentiable design, the smooth domain and the corpus numbers;
[`doc/log.md`](doc/log.md) has the milestone log;
[`doc/plan.md`](doc/plan.md) the plan;
[`doc/notes/`](doc/notes) the reference's behaviour, file by file and formula by
formula.

```ocaml
open Kinetix

let spec = Spec.large in
let level = Level.create Nx.float32 spec in
let env =
  Env.make
    spec
    ~params:(Params.default Nx.float32)
    ~action:`Multi_discrete
    ~observation:`Pixels
    ~reset:(Env.Reset.of_level level)
    ()
in
let obs, state = Env.reset env (Nx.Rng.key 0) in
(* obs is the image: [125; 125; 3] in [0;1], on the device, one kernel per step *)
let result =
  Env.step env (Nx.Rng.key 1) state (Action.noop `Multi_discrete spec Nx.float32)
in
ignore (Pixel.render spec result.Env.Result.state)
```

## The pixel path

Training a policy from pixels makes the renderer part of the training loop, and
the budget is severe: one image per world per step, for a batch of hundreds,
next to a physics step that costs microseconds. So the renderer is a **tensor
program**, not a drawing library call:

- `Kinetix.Pixel.render` composites every shape over a fixed pixel grid with
  elementwise kernels and `where`, so it runs under `Rune.jit` and `Rune.vmap`
  and the image never leaves the device;
- the grid is a constant of the capacity (`Spec.screen / downscale`), and
  `Pixel.cost` states the work in the units the implementation spends it in
  (pixels × shapes), so a benchmark and a test can hold it to a number;
- there is **one** renderer. A still, a window and a training observation are
  the same function at different resolutions, so a picture of a level is
  evidence about what a model saw. Stills go out through `kinetix_render.Png`
  (written here, stored-deflate, no image dependency) and the window blits
  `Pixel.render`'s output as a texture.

This is why the package takes no graphics dependency: `geom.viz` and `hugin`
draw a scene graph on the host, which is the wrong cost at the wrong place.

## Why this is a package and not a project

The level format, the engine, the encodings, the renderer and the metric set are
stable pieces of infrastructure that several projects will want; a training loop
is not. So this package is libraries only:

| Library | What it is | Depends on |
| --- | --- | --- |
| `kinetix` | capacities, parameters, state, collision, solver, step, differentiable rollout, level format, actions, observations, the pixel renderer, reward, environment, samplers, suites | `base`, `nx`, `rune`, `ppx_ptree` |
| `kinetix_render` | PNG stills and the raylib window, plus the debug overlays a human wants and a policy must not see | `kinetix`, `raylib` (window only) |
| `kinetix_eval` | episodes and suites as numbers, and the evaluation loop | `kinetix` |

No `geom`, no `mjc`, no `hugin`. `raylib` is the one graphics dependency and it
is confined to the window, so a headless machine builds and trains with
`kinetix` and `kinetix_eval` alone. A training algorithm, a policy network and a
curriculum live in the project that has them; the executable that runs a loop
links `munin` itself, and no library here does.

## The documents

| Document | What it is |
| --- | --- |
| [`doc/plan.md`](doc/plan.md) | the execution plan: milestones, acceptance, gates, the pixel budget, the deferred list, and how to pick the work up |
| [`doc/notes/01-jax2d-physics.md`](doc/notes/01-jax2d-physics.md) | the engine, step by step: layout, pairs, manifolds, joints, thrusters, solver, integration |
| [`doc/notes/02-kinetix-env.md`](doc/notes/02-kinetix-env.md) | the environment: parameters, episode loop, reward, actions, observations |
| [`doc/notes/03-kinetix-render.md`](doc/notes/03-kinetix-render.md) | the reference's pixel renderer, pixel for pixel, and the symbolic encoders |
| [`doc/notes/04-levels-eval.md`](doc/notes/04-levels-eval.md) | the level file, the level sets, the samplers and the metrics |
| [`doc/adr/0001-two-dimensional-engine.md`](doc/adr/0001-two-dimensional-engine.md) | why the engine is written rather than borrowed |
| [`doc/adr/0002-fixed-capacity.md`](doc/adr/0002-fixed-capacity.md) | why a world is fixed-capacity arrays with data masks |
| [`doc/adr/0003-dtype-and-device.md`](doc/adr/0003-dtype-and-device.md) | why every tensor is payload- and device-polymorphic |
| [`doc/adr/0004-pixels-are-the-renderer.md`](doc/adr/0004-pixels-are-the-renderer.md) | why the rasteriser is the only renderer, and why no image library |

## Build and run

```sh
dune build @packages/kinetix/runtest   # the fast suites
dune build @check                      # the gate
dune doc                               # the API reference
```

The bundled level sets are in [`data/levels`](data/levels): Kinetix's own, MIT
licensed, 74 files, `s/` (10), `m/` (24) and `l/` (40), copied verbatim.
