# SOFO

OCaml implementation of Second-order Forward-mode Optimization (SOFO) -- a
second-order sketching method -- based on
[Raven](https://github.com/raven-ml/raven)'s `nx` tensors and `rune`
transformations (`jvp`, `vmap`, `jit`, `custom_jvp`).

SOFO is a second-order optimizer that never backpropagates. At each iteration it
measures the loss and its curvature along a random **k-dimensional subspace** of
parameter space — a _sketch_ — with a single batched forward-mode pass, solves
the resulting **k×k** damped system for a step (Algorithm 1 of [Yu et al.,
NeurIPS 2024](#reference)), and moves along it. With k ≪ P the solve is cheap and
the pass is parallel, and because nothing is taped, memory is constant in the
time horizon — the property that makes the method interesting for RNNs trained
(or even meta-trained) over long sequences.

The library splits along what can be compiled:

- **Sketching** (`Sofo.sketch`) — runs the loss under a named `Rune.vmap`
  around `Rune.jvp`: the map carries k tangent lanes through one forward pass,
  so every tensor's tangent is its whole `k`-lane batch. Every little loss marks
  itself with `Sofo.observe` (or the packaged `Sofo.mse` / `Sofo.sse` /
  `Sofo.softmax_ce`); a mark is a unit-result `Rune.custom_jvp` whose rule
  gathers the prediction's lanes with `Rune.lanes` and adds the block `YᵀHY` to
  a `Rune.Total` the sketch driver collects. The result is the loss, the
  gradient sketch `C = Θᵀ∇c`, `G̃`, the sampled directions `Θ`, and the
  whitening `Q = (ΘᵀΘ)^{-1/2}` — computed in the program by Newton–Schulz, so
  the solve that follows factors nothing but the sketched GGN. This half
  differentiates, and it jits (`Sofo.Optim.sketch_jit`).
- **Updating** (`Sofo.Optim`) — Algorithm 1's damped subspace solve
  `θ ← θ − η·Θ·U(S + γI)⁻¹UᵀC`, and the shift. The solve needs the
  eigendecomposition of the whitened `G̃` — the one factorization left. That compiles — `Nx.eigh` is lowered
  to Jacobi rotations and `Rune.jit` traces it — but the eager kernel is the
  fast one: every backend (`nx.cpu`, `nx.cuda`, `nx.amd`) carries a blocked
  routine — LAPACK's on the host, and on a GPU Jacobi only up to order 32,
  bidiagonalization and QR past it — and it replays three to six times faster
  than the compiled program. So the solve runs eagerly at O(k³) — the cheap
  part, 1.6 ms at `k = 128` on the host, against a model with P ≫ k parameters
  — where the sketch ran, and only `k`-sized numbers cross to the host when
  that set computes with no kernels (see
  [`doc/jit-solve.md`](doc/jit-solve.md)). The shift compiles, and runs where
  the parameters live.

A loss is ordinary OCaml either way. Inside a sketch, `Sofo.observe` is a
`custom_jvp` that only the sketch's total intercepts; under every other Rune
transformation it does nothing. The same `objective` therefore trains under
`Rune.value_and_grad` (with, say, `Vega.adam_step`), under a bare `Rune.vmap`
around `Rune.jvp` (a first-order subspace method), or under `Sofo.sketch` —
swap the driver, not the model. A mark is made when the loss is traced, so a
sketch is given the uncompiled loss: a `Rune.jit`ed loss first traced outside
a sketch keeps no marks, and sketches with a zero `G̃`.
`Sofo.Optim.sketch_jit` compiles the loss itself.

## A quick look: `example/linear.ml`

Student–teacher linear regression with ill-conditioned inputs: draw a teacher
`W*`, a student `W`, and minibatches `y = x·W*`, then train the student with
the SOFO update. This is the whole example, with `-dev` read by `Cmdargs`
(run it with `dune exec example/linear.exe`, and add `-- -dev nv` or
`-- -dev amd` to run it on an NVIDIA or AMD GPU — a GPU whose kernels the
build has, `nx.cuda` for NVIDIA sm_89 and `nx.amd` for AMD gfx12, also solves
there):

```ocaml
open Base
open Nx

let d_in, d_out = 100, 3
let batch_size = 512
let max_iter = 10_000
let lr = 0.1
let n_tangents = 128
let damping : Sofo.Optim.damping = `Absolute 0.

(* A GPU set computes eagerly only when it is minted with the library of
   kernels for its GPU, and the solve of [Sofo.Optim.update_jit] runs there
   when it does; a GPU neither library computes on is used without kernels and
   computes under [Rune.jit] alone. nx.cuda covers NVIDIA sm_89, nx.amd AMD
   gfx12. *)
let device, kernels =
  match Cmdargs.get_string "-dev" with
  | Some "amd" | Some "AMD" ->
    let gpu = Rig.open_ (Rig_amd_amdgpu.gpu 0) |> Stdlib.Result.get_ok in
    let kernels =
      if Nx_amd.computes_on gpu then Some (module Nx_amd : Nx_kernel.S) else None
    in
    gpu, kernels
  | Some "nv" | Some "NV" ->
    let gpu = Rig.open_ (Rig_nv_nvidia.gpu 0) |> Stdlib.Result.get_ok in
    let kernels =
      if Nx_cuda.computes_on gpu then Some (module Nx_cuda : Nx_kernel.S) else None
    in
    gpu, kernels
  | _ -> Rig.host, None

module D = (val Nx.devices ?kernels [ device ])

let placement = D.on

module Model = struct
  module P = struct
    type (_, 'd) t = 'd float32_t [@@deriving ptree]
  end

  let ptree : ((D.d float32_t, D.d) P.t, D.d) Nx.Ptree.t = Nx.Ptree.instantiate (module P)

  let init ~d_in ~d_out =
    let open Nx.Infix in
    Rng.normal float32 [| d_in; d_out |] /$ Float.(sqrt (of_int d_in))

  let forward (w : _ P.t) x =
    let open Nx.Infix in
    x *@ w
end

let student = Model.init ~d_in ~d_out |> Nx.Ptree.place (module Model.P) placement

let minibatch =
  let open Nx.Infix in
  let teacher = Model.init ~d_in ~d_out |> place placement in
  (* draw inputs from an ill-conditioned Gaussian;
     this covariance is the GGN (and also the Hessian in this case)! *)
  let input_cov_sqrt =
    let u, _ = qr (Rng.normal float32 [| d_in; d_in |]) in
    let lambda =
      Array.init d_in ~f:(fun i -> Float.(1. / (1. + square (of_int Int.(i + 1)))))
      |> create float32 [| d_in; 1 |]
      |> fun x -> x / mean x
    in
    sqrt lambda * u |> place placement
  in
  fun ~key bs ->
    let x = Rng.normal_at placement ~key float32 [| bs; d_in |] *@ input_cov_sqrt in
    let y = Model.forward teacher x in
    x, y

let objective params key =
  let x, y = minibatch ~key batch_size in
  let y' = Model.forward params x in
  Sofo.mse ~target:y y'

(* The sketch compiles for the device the parameters are placed on; the
   keys are host values that join them on each call. *)
let sketch_step =
  Sofo.Optim.sketch_jit ~k:n_tangents placement Model.ptree Rng.ptree objective

(* The parameter step is compiled too, and held: building it inside the loop
   would compile it again on every iteration. *)
let update_step = Sofo.Optim.update_jit placement Model.ptree

(* Two streams from one root: the subspace and the data. *)
let root = Rng.key 1985
let dirs_key = Rng.fold_in root 0
let data_key = Rng.fold_in root 1

let rec loop ~i (params : _ Model.P.t) (state : Sofo.Optim.state) =
  if i >= max_iter
  then params
  else (
    (* The minibatch key is its own stream, folded by the step counter: the
       sketch's directions hang off `dirs_key`, so no batch is ever a
       direction the sketch already spent. *)
    let aux = Rng.place placement (Rng.fold_in data_key state.step) in
    let out = sketch_step ~key:state.key ~aux params in
    let params, state = update_step ~lr ~damping state params out in
    let loss = item [] out.loss in
    Stdio.printf "[%05i] loss = %.6f\n%!" i loss;
    loop ~i:(i + 1) params state)

let state = Sofo.Optim.init ~key:dirs_key ()

let () =
  Stdio.printf
    "device: %s (eager kernels: %b)\n%!"
    (Rig.name device)
    (Nx.Devices.has_kernels D.v)

let _ = loop ~i:0 student state
```

How to read it:

1. **The model is a parameter tree.** `type (_, 'd) t = 'd float32_t
   [@@deriving ptree]` derives its walk, and `Model.ptree`, its
   `Nx.Ptree.instantiate` on the set `D`, is the way sofo, Rune and Vega see
   every parameter leaf, whatever the model's shape. Everything else the loss
   reads gets a structure the same way; here it is `Rng.ptree`, the key
   a minibatch is drawn from.
2. **The loss is a plain function that marks its own curvature.**
   `objective` draws a minibatch and returns a scalar. `Sofo.mse` computes the
   mean squared error _and_ observes it with the exact MSE curvature; for custom
   little losses, use `Sofo.observe ~y ~curv l`. Outside a sketch the marking is
   inert, so the same `objective` can be handed to `Rune.value_and_grad`.
3. **The aux tree is for everything that is not a parameter.** Here it is the
   RNG key the minibatch is drawn from. It is _data_: the sketch never
   differentiates it and the update never moves it, but it rides the input tree
   of the compiled step, so a new batch is a new input rather than a new trace.
   The two streams are split from one root — `dirs_key` for the subspace,
   `data_key` for the minibatches, folded by the step counter — so a batch and
   a direction are never the same draw. The library keeps the direction lanes
   one fold below the key it is given for the same reason: a caller's own key
   derived from the state's cannot coincide with a lane.
4. **The sketching half is compiled once.** `Sofo.Optim.sketch_jit
   ~k placement Model.ptree Rng.ptree objective` builds the whole
   `(key, aux, params)` computation under `Rune.jit` and returns the function
   to call: the first call traces and compiles, every later one replays. The directions Θ are drawn
   _inside_ it, from the key input, so replaying it each step samples a fresh
   128-dimensional subspace without retracing.
5. **The loop replays, solves, steps.** One compiled call produces the loss, `C`,
   `G̃`, the Gram ΘᵀΘ and Θ; `Sofo.Optim.update_jit` solves eagerly from those
   numbers — by the backend where they lie: the example mints its set with
   `nx.cuda`/`nx.amd` kernels for a GPU they compute on, and without kernels
   for one they do not, which brings the k-sized matrices back to the host —
   shifts the parameters in a compiled step where they live, and advances the
   direction stream with the parameters, so the next iteration cannot reuse the
   subspace it just measured. The step is built once, outside the loop:
   `Rune.jit` caches per closure, so `Sofo.Optim.update` — which builds one per
   call — would compile it again every iteration. The parameters are placed on
   the device `-dev` names (`Nx.Ptree.place`), and everything that touches them
   is compiled for it. `damping = \`Absolute 0.`
   and `lr = 0.1` make it a scaled Newton step inside the subspace.

## API at a glance

| What you want                                    | Entry point                                                                                          |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Draw a subspace Θ                                 | `Sofo.Optim.directions structure ?key ?custom ~k params`                                             |
| Turn a list of custom tangents into Θ             | `Sofo.Optim.tangents structure ts`, for the `?custom` of `directions`, `step` and `sketch_jit`        |
| Measure loss, `C`, `G̃` at `params`, eagerly       | `Sofo.sketch structure loss params dirs` → `('p, 'd) Sofo.sketch`                                    |
| Compile the measurement for a training run        | `Sofo.Optim.sketch_jit ~k placement structure aux_structure loss` → `~key ~aux ?custom params`       |
| One step on a compiled measurement                | `Sofo.Optim.update ~lr ?damping ?preconditioner placement structure state params out`                |
| One step on an eager sketch                       | `Sofo.Optim.update_sketch structure ~lr ?damping ?preconditioner sk params`                          |
| One complete eager iteration                      | `Sofo.Optim.step structure ~k ~lr ?custom state ~loss ~params`                                       |
| The damped subspace solve alone                   | `Sofo.Optim.coordinates ?damping ?preconditioner ?gram ggn c`                                        |
| Whiten the basis, apply coordinates               | `Sofo.Optim.gram`, `Sofo.Optim.apply`, `sk.apply`                                                    |
| Describe a little loss's curvature                | `Curv.scale`, `Curv.diag`, `Curv.softmax_ce`, `Curv.hvp`                                             |
| Mark a little loss by hand                        | `Sofo.observe ~y ~curv l`                                                                            |
| Packaged little losses (value + observation)      | `Sofo.mse`, `Sofo.sse`, `Sofo.softmax_ce`                                                            |
| Direction stream and iteration counter            | `Sofo.Optim.init`, `Sofo.Optim.next`                                                                 |
| Damping and preconditioning policy                | `` `Relative_from_top`` (default), `` `Absolute``, `` `Relative_from_bottom``, `` `Inverse``, `` `Inverse_sqrt`` |

The API reference lives in [`lib/sofo.mli`](lib/sofo.mli), whose doc comments
are the intended documentation.
[`doc/jit-solve.md`](doc/jit-solve.md) is why the subspace solve is the one
thing in the loop that is eager rather than compiled: what the eager backends
do that the compiler does not, and what it costs to run, measured on the host
and on a GPU.

## Examples

| Example                    | What it shows                                                                                                                                                                                                            |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `example/linear.ml`        | The minimal compiled loop shown above: ill-conditioned linear regression, one `Rune.jit`ed sketch, the eager solve and the compiled shift.                                                                                |
| `example/lorenz.ml`        | The paper's Lorenz endpoint task: a small RNN (`Rune.scan`) trained by the compiled SOFO loop, with an Adam loop (`Rune.value_and_grad` + `Vega.adam_step`) over the same `objective` kept (commented out) for comparison.                                                  |

```bash
dune exec example/linear.exe -- -dev nv
dune exec example/lorenz.exe -- -d /tmp -dev nv
```

## Building and testing

Requires OCaml ≥ 5.5 (algebraic effects), `nx`, `rune` and `ppx_ptree`; the
examples additionally use `vega`, `jera`, `nx.io`, `nx.cuda`, `nx.amd`,
`bos`, `cmdliner`, [`cmdargs`](https://github.com/hennequin-lab/cmdargs) and
`stdio`.

```bash
dune build            # library, examples and tests
dune test             # the windtrap suites in test/
dune exec example/linear.exe
```

`test/test_sketch.ml` checks the frontend (including the batched-AD path),
`test/test_curv.ml` checks every curvature description against
`Rune.jacfwd' (Rune.grad' f)`, `test/test_compose.ml` checks composition with
scans, maps and reverse mode, and `test/test_optim.ml` checks the solve, the
step and the compiled half — mostly reference-free, since a loss that is exactly
quadratic makes the sketch's second-order model exact.

## Status

A research prototype: the API is unstable and nothing is released on opam.
The sketching frontend (`Sofo.Curv`, `observe`, `mse`, `sse`, `softmax_ce`,
`sketch`), Algorithm 1's update (`Sofo.Optim`, including the compiled half), the
examples and the test suites are all implemented.

## Reference

Youjing Yu, Rui Xia, Brooke Ma, Máté Lengyel and Guillaume Hennequin,
_Second-order forward-mode optimization of recurrent neural networks for
neuroscience_, NeurIPS 2024 —
[OpenReview](https://openreview.net/forum?id=Pox8jNQOo5) ·
[proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a791a086d7643ecf53608e57cd5889f0-Abstract-Conference.html).

The batched forward mode this library builds on is a named `Rune.vmap` around
`Rune.jvp`, with `Rune.lanes` and `Rune.Total`; the sketch driver is the only
place all four are composed. See the [Raven](https://github.com/raven-ml/raven)
repository.

## License

ISC — see the headers of the source files.
