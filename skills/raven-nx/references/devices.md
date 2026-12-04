# Device sets, placement and routing

Read the Device sets section of `nx.mli` alongside this file. The monorepo
depends on this machinery more than on any other part of Nx.

## Why the set is a type parameter

A value is `('v, 's, 'd) Nx.t`. `'d` is a brand minted by `Nx.devices`. Values
of two brands never meet in typed code, so a function that is polymorphic in
`'d` is placement-polymorphic by construction, and a function that hard-codes
`Nx.host` fails to typecheck when applied to a GPU value.

`Nx.devices` is generative:

```ocaml
let module A = (val Nx.devices [ Rig.host ]) in
let module B = (val Nx.devices [ Rig.host ]) in
(* A.d and B.d are distinct. A value of A.d does not combine with one of B.d. *)
```

`Nx.Placement.same` and `Nx.Placement.equal` compare placements across
brands; `same` returns a type equality when the brands name one set.
`Nx.Devices.to_list s` is the device list of a set; the lab's tests use
`Nx.devices (Nx.Devices.to_list Nx.Host.v)` to mint a second host set.

## Minting a set

```ocaml
val devices : ?kernels:(module Nx_kernel.S) -> Rig.t list -> (module Devices)
```

- The list must be non-empty and repeat no device (`Rig.equal`).
- Without `~kernels`, a set whose every device runs on the host (`Rig.runs_on_host`)
  is computed eagerly by `nx.cpu`. Any other set has no eager kernels:
  creations are made on the host and placed, and every other operation raises
  where it would make elements, naming the `place` onto a set with kernels or
  the compiler (`Rune.jit`) that would compute it.
- `~kernels` must compute on every device of the set:
  - `(module Nx_cuda)` (`nx.cuda`) for NVIDIA `sm_89` GPUs;
  - `(module Nx_amd)` (`nx.amd`) for AMD RDNA4 GPUs (`gfx1200`, `gfx1201`);
  - `(module Nx_metal)` (`nx.metal`) for Apple GPUs of Apple7 or later.
- Check `Nx_cuda.computes_on d` / `Nx_amd.computes_on d` / `Nx_metal.computes_on d`
  before passing `~kernels` if a fallback to `Rune.jit`-only is wanted.
  `Nx.Devices.has_kernels s` reports whether a set computes eagerly.

`module type Devices` is:

```ocaml
type d
val v : d Devices.t
val on : d Placement.t
val split : axis:int -> d Placement.t
```

`Nx.Host : Devices with type d = host` is the process host.

```ocaml
module D = (val Nx.devices ?kernels [ device ])
module P = struct
  type (_, 'd) t = 'd float32_t [@@deriving ptree]
end
let placement = D.on
let params = Nx.Ptree.place (module P) placement params
```

## Placements

```ocaml
val on       : 'd Devices.t -> 'd t
val device   : 'd Devices.t -> Rig.t -> 'd t
val split    : axis:int -> 'd Devices.t -> 'd t
val mesh     : 'd Mesh.t -> (int * string list) list -> 'd t
val partial  : 'd Mesh.t -> string list -> (int * string list) list -> 'd t
val closed   : 'd t -> 'd t
val uncut    : 'd t -> 'd t
val cut_axes : 'd t -> int list
val devices  : 'd t -> 'd Devices.t
val equal    : 'd t -> 'e t -> bool
val same     : 'd t -> 'e t -> ('d, 'e) Type.eq option
val pp       : Format.formatter -> 'd t -> unit
```

- `on s` holds the whole value on every device: every device computes the
  same bytes. This is the default for small parameters and replicated state.
- `device s d` holds the whole value on one device.
- `split ~axis s` cuts one axis into windows, one per device in order,
  evenly: the first `n mod k` windows get `n / k + 1`.
- `mesh m cuts` lays the devices over named axes, major first. An axis cut
  over several mesh axes is cut over the product of their extents, numbered
  major first.
- `partial m sums cuts` is a `mesh` whose value is a sum over the mesh axes
  `sums`: each device holds a term, and a group of devices holds the sum.
  `closed p` marks it no longer a sum. A product asked for its sum, with
  `Nx.contract ~sum:true`, `Nx.matmul ~sum:true` or `Nx.einsum ~sum:true`,
  leaves such a partial; `Nx.place` onto a placement that is no sum closes
  it. Application code sees a closed value; `partial` and `closed` are for
  library code that delays the close.
- `uncut p` is `p` with every axis whole, each mesh axis holding copies.
  `Nx.beside x` is `uncut (placement x)` and no sum.
- `cut_axes p` returns the axes `p` cuts into two or more windows, in
  increasing order.
- `with_leading_axis` / `without_leading_axis` / `leading_axis` are hidden
  for interpreters that map over a new leading axis (`Rune.vmap`). Not for
  application code.

`Nx.Placement.pp` prints a placement as `CPU`, `on [CUDA:0; CUDA:1]`,
`split ~axis:0 [CUDA:0; CUDA:1]`, or a mesh's extents, sums and cuts.

## Creating at a placement

Every host creation has an `_at` form, and every creation has a `_like` form:

```ocaml
zeros_at     : 'd Placement.t -> ('v,'s) dtype -> int array -> ('v,'s,'d) t
full_at      : 'd Placement.t -> ('v,'s) dtype -> int array -> 'v -> ...
arange_at    : 'd Placement.t -> ('v,'s) dtype -> int -> int -> int -> ...
eye_at       : ?m:int -> ?k:int -> 'd Placement.t -> ('v,'s) dtype -> int -> ...
normal_at    : 'd Placement.t -> ?key:'d key -> (float,'s) dtype -> int array -> ...
fftfreq_at   : 'd Placement.t -> (float,'s) dtype -> ?d:float -> int -> ...
hann_at      : 'd Placement.t -> (float,'s) dtype -> int -> ...
zeros_like   : ('v,'s,'d) t -> ('v,'s,'d) t
scalar_like  : ('v,'s,'d) t -> 'v -> ('v,'s,'d) t
```

`scalar_at` places at `uncut p`: a 0-d value has no axis to cut.

An `_at` form raises `Invalid_argument` where the placement cuts an axis the
shape lacks. A `_like` form makes the value where its argument lies, or whole
on each of its devices where the shape has no axis the placement cuts.

A function meant for every set writes its constants beside its operands:

```ocaml
let shift (type d) (x : (float, 's, d) Nx.t) =
  Nx.add x (Nx.arange_f_at (Nx.beside x) (Nx.dtype x) 0. 3. 1.)
```

Without the annotation OCaml infers `x`'s set as `host`, and the error appears
at the application, not at the constant.

## Moving values

```ocaml
val place     : 'e Placement.t -> ('v,'s,'d) t -> ('v,'s,'e) t
val placement : ('v,'s,'d) t -> 'd Placement.t
val beside    : ('v,'s,'d) t -> 'd Placement.t
```

`place p x` gives `x`'s elements at `p`. Each device of `p` holds its window
over `x`'s memory where `x` already lies there, or where the host addresses
both (`Rig.reaches`); otherwise it copies the window. Across sets it changes
the brand. Placing onto `Nx.Host` from another set waits on `x`'s set;
elsewhere it returns as `Rig.Buffer.submit_copy` returns.

Raises:

- `Invalid_argument` if `p` cuts an axis `x` does not have, or is partial
  on boolean/`bit`/`int4`/`uint4`;
- `Rig.Lost` for a lost device;
- a failed check, as a wait does.

`beside x` is where a constant of another shape combines with `x`. A value at
`placement x` (not `beside x`) is cut along its own axes, which need not line
up with `x`'s. For `x` of shape `[4; 3]` split along axis 0,
`arange_at (placement x) ...` is split along its only axis, which `add x`
reads along axis 1, and raises. Use `beside`.

## Routing: what an operation does with placements

An operation computes where its operands lie and moves none of them unless
forced by a partial sum/gather/scatter/architecture rule:

- The result lies at the union of the operands' cuts, joined in operand
  order (a gather's or scatter's positions go last).
- A cut of an axis that becomes a result axis cuts that axis over the same
  devices.
- A cut of an axis read whole cuts nothing: an operand whole on every device
  is read by a view of each device's window.
- A reduction or contraction along a cut axis computes by partials where
  every operand holding the axis is cut alike, and cuts nothing in the result.
- A scan keeps the cut along its axis. A scatter writes the updates that land
  in each device's window.
- On a mixed-architecture set (e.g., GPU beside a software device), windows
  held by multiple architectures compute on the first device's architecture
  and copy to the others.

A refusal raises `Invalid_argument` naming the function, the operand (numbered
from 0 in `Prim.t` order), where it lies, where it is read, and the `place`
call that fixes it:

```
Nx.matmul: operand 1 lies at split ~axis:1 [CUDA:0; CUDA:1] and is read at
split ~axis:0 [CUDA:0; CUDA:1]; Nx.place (Placement.split ~axis:0 s) y
```

Functions of several operations (`composite ~by args f`) translate inner
operand refusals back to the outer argument name and placing function.

A gather or scatter whose positions cannot be read where they lie moves only
the positions, 8 bytes each, to the devices that read them. No other operand
moves.

## Multi-device patterns

Data-parallel batch:

```ocaml
module D = (val Nx.devices [ gpu0; gpu1 ])
let p = D.split ~axis:0                    (* cut the batch axis *)
let x = Nx.place p x
let y = Nx.sum ~axes:[ 1 ] x               (* each device sums its window *)
let total = Nx.sum y                       (* partials close in the result *)
```

Model parallel by mesh:

```ocaml
let m = Nx.Mesh.v D.v [ "row", 2; "col", 2 ] in
let p = Nx.Placement.mesh m [ 0, [ "row" ]; 1, [ "col" ] ] in
```

A reduction over a cut axis produces a result cut nothing: the devices
compute partials and the operation closes them. A product asked for its sum
is the exception: it leaves a partial placement, and `Nx.place` closes it
(via reduce-scatter when `p` cuts an uncut axis over the summed mesh axes, or
all-reduce otherwise). A broadcast's cotangent is summed over repeated axes
first, so the gradient of a bias added to a cut batch moves no activation
(see `rune.mli`, "Placement" under tangents).

## Waiting

A set's devices compute while the caller goes on. The host waits only at a
wait: `Nx.sync`, `Nx.wait_checks`, a read (`item`, `to_array`, `to_bigarray`,
`Repr.read`), or `Nx.place` onto `Nx.Host`. A loop that never waits holds
the values of the steps its devices' queues hold; a submit waits for room
once a queue is full.

A check on a non-host set is computed where its data lies and raises at the
next wait on that set (`sync`, read, or `wait_checks`). A check that no wait
follows never raises.

## The GPU boundary

- A GPU set minted without `~kernels` has no eager kernels: creations are made
  on the host and placed; every other eager operation raises.
- `Rune.jit` compiles through tolk and runs on the device, whether or not
  `~kernels` was passed. A compiled call's results lie where eager computation
  would place them.
- `Rune.jit` traces the operations, so a program on a GPU set can create
  constants with `_at` and operate on them.
- A value `f` captures on another device, which `f` places where the program
  computes, is copied there once per program; the program holds the copy.

When targeting `Rune.jit` without `~kernels`, initialise on the host and cross
to the device at the jitted boundary:

```ocaml
(* Host: model, optimizer state, data and keys. *)
let init_key = Nx.Rng.key 0 in
let train_key = Nx.Rng.key 1 in
let params = Model.init ~key:init_key ~d_in ~d_out in
let state = Optim.init params in
let x, y = load_data () in

(* Device: cross once, just before the first jitted call. *)
let params = Nx.Ptree.place (module Model.P) D.on params in
let state = Nx.Ptree.place (module Optim.State) D.on state in
let x = Nx.place D.on x in
let y = Nx.place D.on y in
let train_key = Nx.Rng.place D.on train_key in

(* The jitted step returns device values; the recursive loop keeps them. *)
let rec train ~i (params, state) =
  if i = 0 then params
  else
    let params, state, _ = step train_key (params, state) x y in
    train ~i:(i - 1) (params, state)
```

Why this order:

- A model initialised with `Nx.zeros`, `Nx.Rng.normal` and friends is a host
  value. Placing it at initialisation when the set has no kernels would make
  every later host operation on it raise.
- `Nx.Rng.key seed` is a host key. Place it with `Nx.Rng.place D.on k` just
  before the jitted function that draws from it. A host key draws on the host;
  a placed key draws where the program computes.
- A jitted call's results are at the placement eager computation gives them.
  When the step returns the parameters and state, they stay on the device.
  Moving them back per iteration copies and waits.
- Host reads (`Nx.item`, `Nx.to_array`) wait on the set. Read the loss at the
  reporting interval, not every step.

Only values on the jitted path need the device. Host control flow, schedules
and logging stay on the host. See `raven-rig` for device opening idioms.
