# Tracing, keys and `jit`

Read the Tracing, Compilation, Donation, Checks and Numerics sections of
`rune.mli` with this file.

## What runs when

| Kind | Example | Behaviour |
| --- | --- | --- |
| transformation | `jvp`, `grad`, `vjp`, `vmap` | runs its function once per call, over values carrying tangents or lanes |
| construct | `scan`, `iterate`, `switch`, `root`, `remat`, `jit` | traces its function over stand-ins and runs a program |

A construct other than `jit` traces its functions each time it is called: at
each call outside a `jit`, and inside one at each trace of the `jit`. A
`jit` traces once per key. A loop's step is traced once per trace of the
loop, whatever the number of steps, so the step's code and side effects run
once per trace.

`Rune.program` and `Rune.eval_shape` trace without compiling or computing:

```ocaml
val program    : ('a,'d) Ptree.t -> ('b,'d) Ptree.t -> ('a -> 'b) -> 'a -> program
val pp_program : Format.formatter -> program -> unit
val eval_shape : ('a,'d) Ptree.t -> ('b,'d) Ptree.t -> ('a -> 'b) -> 'a -> 'b
```

`program a b f x` runs `f` once over stand-ins of `x`'s arrays and returns
what it staged. `pp_program` prints constants, parameters, equations,
constructs and outputs; the numbering is stable across traces, so two
functions can be diffed. `eval_shape` returns `f x`'s structure with each
array a stand-in; `Nx.shape`, `Nx.dtype` and `Nx.placement` work, anything
else raises. Use `eval_shape` to check shapes before a run, and `program` to
see why a trace fails.

`Rune.footprint s f x` reports the bytes the first call of `jit s f` over
`x` allocates on each device and the host, without linking or running the
program:

```ocaml
val footprint :
  ('a -> 'b, 'd) Ptree.fn -> ('a -> 'b) -> 'a -> (Rig.t * int) list
```

Use it to plan memory for a compiled step whose shapes are fixed (`s` must
have one argument; bundle multiple inputs into a pair or record).

## Stand-ins and what a traced function may do

A stand-in has a dtype, a shape and a placement, and no elements. Therefore:

- `Nx.item`, `Nx.to_array`, `Nx.to_bigarray`, `Nx.print` and `Nx.map_item`
  of a stand-in raise, naming the construct: `["Nx.item: the value is traced
  by Rune.scan"]`.
- An OCaml `if` on a stand-in cannot work. Use `switch`, `cond`, `where`, or
  `iterate`.
- A draw without `~key` raises, naming the construct. Draw from a key the
  step receives, captures or computes, with `~key` or inside
  `Nx.Rng.with_key`.
- An operation that reads no stand-in computes once, at the call, except in
  `switch`, `remat`, a `root`'s `solve` and `jit`, which stage every
  operation their functions apply, captured values included.

A traced function reads what it captures when it is traced. That includes a
`ref`'s contents, a mutable value, a handler of the caller's own effect and
domain-local state. Under `jit`, that is the first call of each key. Pass
state as an argument instead.

`Rune.lanes` and `Rune.lane_index` raise outside the map that names them.
`Rune.lane_count` is safe everywhere and returns `None` outside.

## Keys

`jit s f` keeps one program per key. A key is the abstract value of a call's
arguments:

- their `Nx.Ptree.val-visits`, including integers and variant cases the walk
  reports;
- each array's dtype, shape and placement;
- for each name `f` passes to `lanes`, `lane_index` or `lane_count` as it is
  traced, the number of lanes of that map, or that none is around;
- the placement of the running value of each `Total` `f` adds to, where it
  differs from the first trace;
- whether a `Probe.collect` of each probe `f` emitted to is open.

Elements are not part of the key. Neither is whether an argument is donated.

Consequences:

- Two calls with the same shapes and dtypes share a program even when their
  values differ.
- A shape that changes between calls is a new key: a new trace and compile.
  Pad to a fixed shape, or bucket the shapes.
- An integer in a structure that a `Walk.int` (or `[@ptree.int]`) reports is
  part of the key. A window or block size written as a plain OCaml `int`
  outside the structure is captured at the trace and silently frozen.

A call whose key is being traced waits for that trace, except on the tracing
thread itself (or a fiber it resumes), where it traces again. Domains share
programs.

## Life cycle of a compiled function

1. `let g = Rune.jit s f` makes a compiled function with no program. `g` must
   be bound once.
2. The first call of `g` with a new key traces `f` into a program.
3. The first call that runs the program compiles it for the call's variant.
4. Later calls with that key and variant run the compiled program.
5. A transformation around a call derives programs from its key's, once per
   derivation, and compiles them as it does the key's.

A variant is the layout of the arguments in memory (strides, offset phase
from the last 16-byte boundary, donation) together with tolk's settings
(`BEAM`, `JITBEAM`, `DEBUG >= 2`). A view reads in place from a program
compiled for its layout.

`?beam:n` searches each kernel for the fastest variant and times candidates
on the device, which makes the first call much longer. `?parallel:n`
compiles on up to `n` domains. Both override the `BEAM`, `JITBEAM` and
`PARALLEL` settings. A call inlined in an enclosing `jit` compiles as that
one's program does.

## Polymorphic `jit` over device sets

`Rune.jit` takes `'d` as a type parameter of `s`. If a helper builds a jitted
step that closes over a device-typed value, OCaml generalises `'d` before the
caller can pin it, or locks it to one set. Pass device-typed values as
arguments to the jitted function, or store the compiled function in a record
parameterised by `'d`:

```ocaml
type 'd step = { run : 'd Nx.float32_t -> 'd Nx.float32_t }
```

## Donation under `jit`

A call consumes the donated handles among its arguments (`Nx.donate` /
`Nx.Ptree.donate`). Calling `Nx.donate x` ends `x` immediately; a later use
of the handle raises naming `Rune.jit`. A result may take a donated
argument's memory where dtype, element count and placement match, no check
reads the argument, and the result reads it only at each element's own
index (or is the argument itself, or reads no donated argument while nothing
reads it). Over several devices, each piece on a device lends its memory
to the result's piece on that device. A donated argument whose memory another
value shares, or that is a view off 16 bytes or out of C order, lends nothing.

A traced function reads a handle it captures as its arrays and consumes
nothing; its memory is shared from then on.

## Placement and multi-device compilation under `jit`

A compiled call's results are fresh, at the placement eager computation gives
them, except a result that takes a donated argument's memory.

Over several devices of one set (cut with `Placement.split` or
`Placement.mesh`, `Placement.on`, or per-device), `jit` compiles each device's
windows into kernels compiled once per target architecture, moving windows
only where eager computation moves them (`Nx` routing rules). A program
that spans several machines (`Rig.host_of`) raises at the call.

When targeting a GPU set minted without `~kernels`:

- Initialise models, optimizer state, data and keys on the host and place
  them at the boundary of the first jitted call (`Nx.place`,
  `Nx.Ptree.place`, `Nx.Rng.place`).
- A jitted training step returns its parameters and state on the device, and
  a recursive loop threads them and keeps them there.
- Host reads (`Nx.item`, `Nx.to_array`) wait on the set. Read the loss at the
  reporting interval, not every step.

## Checks under `jit`

`Nx.check`, a sampler's parameter domain, an `iterate` past `max` and a
`switch` index out of range are computed with the program. They are one check
of the call, made as it returns:

- on the host it raises at the call and the results are lost;
- on another set the call returns its results and the failure raises at the
  next wait on that set (`Nx.sync`, `Nx.wait_checks`, or a host read).

## Evaluated programs

The compiler declines some programs and runs them as nx operations, giving
eager's values. A program is evaluated when it holds:

- a map's `lanes` or `lane_index`;
- an emission whose check on the host must keep order before failing;
- the tangents of a `custom_vjp`'s results;
- an operation tolk does not lower;
- a kernel its device cannot compute (`Tolk.Device.Uncomputable`, e.g.
  `float64`/`complex128` on Metal, or host code where rig links none such
  as `ppc64le`/`riscv64`);
- a check whose flags lie on another set than the program's first argument/result;
- a construct over several devices that multi-device compilation does not
  lower (e.g. a `scan` over rows cut along axis 0, an `iterate` that stacks
  its steps, a `Total` addition inside a loop step or branch over several
  devices);
- a device that computes nothing (`Rig.computes` is false).

A declined program that runs a `callback` is split around it: each maximal
stretch with no callback and no total addition becomes a compiled call of its
own, and the callbacks and additions between them are evaluated.

On a set without kernels, a declined program or stretch raises
`Invalid_argument` naming what the compiler declined. `Tolk_engine.compiles`
reports beforehand whether a device's compiler runs on this machine.

## Debugging a retrace

Set `RUNE_JIT_DEBUG=1` before rune initialises. Each retrace prints on
standard error the first difference between its key and the latest call's key,
and the first call to find its program or a variant declined prints why
(as well as moves between devices on multi-device sets).

Other tools:

```ocaml
Rune.derivations ()   (* programs derived from compiled calls *)
Rune.evaluations ()   (* compiled calls the compiler declined *)
Rune.variants ()      (* variants lowered and linked *)
Rune.lowerings ()     (* times compiled programs were lowered to tolk graphs *)
```

The counters are per domain and intended for suites. They are still the
quickest way to confirm that a program is not retracing.

Typical causes of a retrace:

| Symptom | Cause |
| --- | --- |
| retrace every call | `Rune.jit s f x` written at the call site |
| retrace when a batch size changes | shape is part of the key; bucket or pad |
| retrace after adding a field | visits changed; the walk reports a new leaf or report |
| retrace inside `vmap` | `lane_count` or a named map's lane count changed |
| trace error naming a capture | a value another transformation tracks is captured; pass it as an argument |
| trace error naming `Nx.item` | a read of a stand-in; use `switch`/`cond`/`where` |
| trace error naming a draw | a sampler without `~key`; scope a key |

## Numerics

A compiled call computes each nx function to the accuracy `rune.mli` states.
A float reduction, scan, contraction or scatter by `Add` combines terms in an
order the compiler chooses (splitting sums into blocks of 256 terms), so its
bits may differ from eager's within the stated error bound. Moves of elements,
casts, comparisons, extremes, integer/boolean arithmetic and elementary
functions on faithful devices (CPU, NVIDIA GPUs) agree with eager within the
bounds stated in `rune.mli`; Apple GPUs flush `float32` subnormals.

For a numerical regression, compare compiled and eager results with a stated
tolerance, not bit for bit. For a NaN, check shapes and dtypes first; a
broadcast that eager accepted and a compiled kernel declines raises at the
call, not inside the program.
