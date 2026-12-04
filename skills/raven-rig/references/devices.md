# Rig devices

Read the preamble and the Devices, Timelines, Order, Domains, Loss and
Reclamation sections of `rig.mli`, and `rig_gpus.mli`. This file is the
practical summary.

## What a device is

A device holds memory and, unless it is an io device, runs work on it.

- `Rig.host` is this process's device (`"CPU"`): its memory is the process's
  memory and its work is the process's own code.
- A driver's device, such as a GPU, runs work its driver places on the
  device's queues. A program opens it with an opener.
- An io device, such as a file (`Rig_disk.device`), holds memory the host
  reads and writes through its library's calls.
- Another machine's devices open through its host, with
  `Rig_remote.connect` or `Rig.open_host`.

A machine has at most one open device per name. Opening a name again while it
is open returns the open device. Opening a lost device's name runs its owed
stop first, then makes a new device, unequal to the lost one, with a timeline
of its own.

A device holds one of the process's 65,535 slots while it is open, while
memory of it or a value its submissions keep remains to return, and while it
is lost and has not stopped. A device that never stops, the process's first
failure, and a device whose timeline passed `2^46` hold their slot for the
rest of the process.

## Openers and `Rig_gpus`

`Rig_edge.opener` is a driver's description of a device. `Rig_gpus` (`rig.gpus`)
lists and opens devices across all GPU paths without naming a driver in
application code:

```ocaml
Rig_gpus.paths     : ?firmware:string list -> unit -> path list
Rig_gpus.first     : ?firmware:string list -> unit -> (Rig.t, string) result
Rig_gpus.open_     : string -> (Rig.t, string) result
Rig_gpus.open_all  : string -> (Rig.t list, string) result
Rig_gpus.opens     : string -> (unit, string) result
```

- `Rig_gpus.open_ "cuda:1"` opens GPU 1 on CUDA; `"cpu"` is `Rig.host`;
  `"cpu:1"` is `Rig.software "CPU:1"`.
- `Rig_gpus.open_all "cuda:0,cuda:1"` opens a comma-separated list of devices,
  refusing duplicates (such as `"cpu,CPU:0"`).
- `Rig_gpus.first ()` tries paths in order: `METAL`, `CUDA`, `NV`, `AMD`,
  `NV-PCI`, `AMD-PCI`.
- `Rig_gpus.opens name` tests opening in a forked child without starting a
  driver in the parent process.

When naming a driver explicitly:

| Device | Opener | Library |
| --- | --- | --- |
| host cores | `Rig.host` (no opener) | `rig` |
| software device | `Rig.software "name"` | `rig` |
| Apple GPU | `Rig_metal.gpu 0` | `rig.metal` |
| NVIDIA, CUDA | `Rig_cuda.gpu 0` | `rig.cuda` |
| NVIDIA, kernel driver | `Rig_nv_nvidia.gpu 0` | `rig.nv.nvidia` |
| NVIDIA, no kernel driver | `Rig_nv_pci.gpu 0` | `rig.nv.pci` |
| AMD, `amdgpu` | `Rig_amd_amdgpu.gpu 0` | `rig.amd.amdgpu` |
| AMD, no kernel driver | `Rig_amd_pci.gpu 0` | `rig.amd.pci` |

Two device families do not use `Rig.open_`:

| Device | How it opens | Library |
| --- | --- | --- |
| files (io device) | `Rig_disk.device`, then `Rig_disk.of_file` / `create_file` | `rig.disk` |
| another machine | `Rig_remote.connect ~key agents` | `rig.remote` |
| ConnectX NIC | `Rig_mlx5.open_` | `rig.mlx5` |
| Broadcom NetXtreme NIC | `Rig_bnxt.open_` | `rig.bnxt` |

```ocaml
val open_     : ?machine:t -> 'a Rig_edge.opener -> (t, string) result
val open_io   : ?machine:t -> string -> (t, string) result
val open_host : machine:string -> 'a Rig_edge.opener -> (t, string) result
```

`Error why` means the device cannot be opened; `why` names the device and the
driver's reason. `Invalid_argument` means the call is misused. `open_` holds
the name's lock while the opener runs, so opens of one name serialise and
opens of other names do not.

`Rig.software name` is the test device: its memory is the host's and its
work runs before `submit` returns, with a timeline of its own.

## Properties

```ocaml
val name            : t -> string
val equal           : t -> t -> bool
val pp              : Format.formatter -> t -> unit
val arch            : t -> string
val instruction_set : t -> string
val bus             : t -> string option
val computes        : t -> bool
val runs_on_host    : t -> bool
val offers          : t -> Rig_edge.memory -> bool
val alignment       : t -> int
val granules        : t -> (int * int) list
val cache_bytes     : t -> int option
val compute_units   : t -> int option
val capability      : t -> 'a Type.Id.t -> 'a option
val host_of         : t -> t
val reaches         : t -> t -> bool
val close           : t -> unit
```

- `name` is for logs (with `"@MACHINE"` on remote devices).
- `equal` is the comparison (`==`). Do not use `=`.
- `arch` is the target architecture (`"sm_89"`, `"gfx1201"`, `"Apple7"`,
  `"x86-64-v3"`, `"arm64+fp16"`).
- `instruction_set` is `"x86_64"`, `"arm64"`, or the arch itself.
- `computes d` is false for an io device.
- `runs_on_host d` is true for `Rig.host` and `Rig.software`. A set of such
  devices computes eagerly through `nx.cpu` by default.
- `alignment d` is the power-of-two byte alignment of non-empty buffers on `d`
  (16 on host, 64 on software, 256 on GPUs).
- `granules d` lists `(from, unit)` pairs of the units `d`'s driver allocates in
  (for example `[(0, 65536); (2097152, 2097152)]` on `Rig_nv_nvidia`).
- `offers d k` says whether `Buffer.create ~memory:k d n` makes that kind
  of memory on `d`.
- `cache_bytes d` is its last-level cache size where the driver states it.
- `compute_units d` is the number of compute units (SMs, GPU cores, or host
  performance cores).
- `capability d k` is a driver-specific capability under a type key.
- `host_of d` is the host of `d`'s machine.
- `reaches a b` says whether `a` can map `b`'s memory. `Nx.place` and
  `Buffer.borrow` depend on it.
- `close d` waits for the work submitted before the call, loses the device
  with the reason `"closed"`, and returns once the driver's stop has
  returned. It raises `Invalid_argument` for `Rig.host`, or if called inside a
  driver call. A library must leave open a device it shares; the code that owns
  the process's use closes it.

## Timelines and points

Work on a GPU is asynchronous. Rig numbers the work submitted to a device with
consecutive integers, in the order the device accepts it. These are the
device's **timeline** values.

```ocaml
val submitted : t -> int      (* last value assigned *)
val signaled  : t -> int      (* last value the device reports reached *)

module Point : sig
  type t [@@immediate]
  val device    : t -> device option
  val value     : t -> int
  val wait      : t -> unit
  val reached   : t -> bool
  val wait_for  : ns:int -> t -> bool
  val submitted : device -> t
  val pp        : Format.formatter -> t -> unit
end
```

A value is **reached** once every value up to it has completed. A point is a
device and a value. `Point.wait` commits the device's work up to that value,
then blocks until it is reached (releasing the domain lock, polling every
200 ms for `Sys.Break`). It raises `Lost` if the device was lost before
reaching it. `Point.reached` answers without blocking and commits as `wait`
does. `Point.wait_for ~ns p` waits at most `ns` nanoseconds and returns `false`
on timeout without losing the device. `Point.submitted d` is the point of the
last value submitted on `d`.

A point is an immediate value: storing one allocates nothing. `Point.device`
returns `None` once the device has stopped and a later device took its slot.

A driver may hold submitted work until it is committed. Every wait commits
the work it waits for; a driver also commits on its own at least once every
`k` values. A program never commits by hand. `signaled` commits nothing, so
the last values submitted may stay unreported until a wait.

## Ordering

Rig orders work by the memory it uses, not by events or fences. Each
allocation records, per device, the point of its last write and the point of
its last use: its **stamps**. The rules:

1. **Device order.** On one device, the work of value `v` follows the work of
   every value below `v`, on every queue.
2. **Parts.** Within a submission, a part follows each earlier part that may
   share memory with it, where one of the two writes. Parts that need no
   order may run concurrently.
3. **Memory.** Work that reads an allocation follows every device's last
   write of it. Work that writes it follows every use of it, by any device.
4. **Waits.** `submit ~waits` makes the work follow the points given.
5. **Host access.** Host code after `Point.wait p`, or after `reached p`
   answers true, follows `p`'s work. `Buffer.read` follows every last write;
   `Buffer.write` follows every use. Copies, blits and fills order the same way.
6. **Host writes.** Work submitted after a host write to memory the device
   addresses sees the write.

Work through a `Submission.unordered` ref is the exception to rule 3: it
follows only device order, and nothing later follows it. Order it yourself
with atomics on flags.

Consequences for application code:

- You do not need to wait after a submit before another submit that reads its
  result: the stamps order them.
- Use `~waits` when two pieces of work on different devices share no memory
  but must be ordered.
- An access follows the stamps that exist when it reads them. If two domains
  submit work on two devices over one allocation and either writes it, order
  the submits yourself.

## Domains

Calls may be made from any domain, concurrently. Calls that may take a lock
raise `Invalid_argument` if invoked from a signal handler, finaliser or
`Gc.Memprof` callback while that thread holds a rig, driver or io lock.
While a wait blocks, it releases the domain lock and checks for `Sys.Break`
every 200 ms.

Host access to one buffer from several domains needs your own synchronisation,
as for any shared bigarray.

## Loss

A device is lost when:

- its driver reports a fault, or fails to take or commit work;
- another exception escapes its driver while it changes memory or code;
- its progress stands still past its hang bound (`hang_ms`, e.g. PCI GPUs);
- its next value would pass `2^47 - 1`;
- its queue waits for a value a lost device never reached;
- `lose` or `close` ends it, `fail` fails the process, or a child of `fork`
  inherits a driver's device.

A loss is final. It spreads only along queue waits for values the lost device
never reached.

```ocaml
exception Lost of t * string
val lost    : t -> string option
val fail    : string -> unit
val lose    : t -> string -> unit
val failure : unit -> string option
```

`Lost (d, why)` prints as `"NAME lost: why"`.

After a loss:

- every use of the lost device, of its memory through any buffer, and of a
  borrow on it raises `Lost`;
- every use of other memory that depends on a point the lost device never
  reached raises `Lost`, because that work may never have run;
- memory the lost device only read raises it only for uses that depend on
  every stamp, and only until the device has stopped.

An array from `Buffer.export` made before the loss reads and writes with no
loss check, and its bytes may be the old ones, the lost work's, or a mix.

`Rig.lose d why` loses `d` at once without stopping its work (until `close`).
`Rig.fail why` fails the process: every device but the host that is not lost
is lost with `why`, and every later open returns `Error why`.

Handle `Lost` at the top of a program. A lost device is not recoverable;
`close` runs its owed stop and lets its memory return.

## Reclamation, budget and capacity

Memory returns on its own once collected, or early via `Buffer.free`:

1. **Collection.** Once every buffer and exported array over the allocation
   is unreachable, the OCaml collector collects it.
2. **Waiting.** It waits until every stamp point is reached or dropped.
3. **Reuse.** It enters the device's cache, which `Buffer.create` reuses with
   empty stamps.
4. **Release.** Cached memory returns to the driver when the cache is freed,
   the budget is lowered, or an allocation needs the room.

```ocaml
type capacity = { total : int; free : int }
val budget     : t -> int
val allocated  : t -> int
val capacity   : t -> capacity option
val charged    : ?memory:Rig_edge.memory -> t -> t
val allocation : ?memory:Rig_edge.memory -> t -> int -> int
val set_budget : t -> int -> unit
val free_cache : t -> unit
```

- `budget` starts at `max_int` for host/io devices and at the driver's total
  for GPUs. `allocated` is what this process holds now (cache included).
- `capacity d` is `Some { total; free }` as the driver reports it at the call
  (or `None` on host, software, io, Metal). `free` counts every process on the
  device.
- `charged ~memory d` is the device whose budget a buffer counts in: `d` for
  `Device` and `Mapped`, and `Rig.host` for `Pinned` (unless the host
  addresses `d`'s memory). `allocation ~memory d n` is how many bytes an
  `n`-byte buffer counts there, rounded up to `Rig.granules d`.
- `set_budget` lowers or raises the budget; `free_cache` returns cached
  allocations and unused staging memory.

An allocation larger than the budget raises `Out_of_memory` immediately. A
program that keeps every buffer reachable and frees none runs out of memory
however large the budget.

## Profiling

```ocaml
module Profile : sig
  type event =
    | Work of { point : Point.t; device : device; lane : string; name : string; start : int; stop : int }
    | Span of { device : device; lane : string; name : string; start : int; stop : int }
    | Allocation of { device : device; time : int; allocated : int }
    | Load of { image : Image.t; binary : string; time : int }
    | Counters of { device : device; name : string; start : int; stop : int; counters : (string * int array) list }
    | Trace of { device : device; name : string; start : int; stop : int; part : int; data : string }
    | Unmeasured of { device : device; time : int; runs : int }
    | Copy of { src : device; dst : device; bytes : int; point : Point.t option; start : int; stop : int }

  val take : (unit -> 'a) -> 'a * event list
  val enabled : unit -> bool
  val now : unit -> int
  val record : event -> unit
  val span : string -> (unit -> 'a) -> 'a
  val output_chrome_trace : out_channel -> event list -> unit
end
```

`Profile.take f` collects events across all devices while `f ()` runs and
waits for pending submitted work before returning. `Profile.span name f` records
a host span on the calling domain. `output_chrome_trace` writes Perfetto /
`chrome://tracing` JSON.

## Other machines

`Rig_remote.connect ~key agents` starts a job with an agent at each host and
port, and opens each machine's host (`Rig_remote.hosts`, `Rig_remote.devices`).
A submit's work on a remote device follows the same ordering rules; a point of a
remote device may be waited on locally. See `rig/doc/07-machines.md` in the
Raven repository for the protocol, launchers (`rig run`) and rails.
