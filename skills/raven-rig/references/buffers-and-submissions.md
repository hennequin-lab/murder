# Buffers, submissions and the Nx boundary

Read the Buffers, Submitting, Claims and Reclamation sections of `rig.mli`.

## Buffers

A buffer is a range of bytes in an allocation on a device. An allocation is
the memory one call made; a view is a buffer over part of another buffer's
bytes in the same allocation; a borrow is a buffer on another device over the
same allocation, without a copy.

```ocaml
module Buffer : sig
  type t
  type device := t
  type kind = Rig_edge.memory = Device | Pinned | Mapped

  val paged_from : int
  val create : ?memory:kind -> device -> int -> t
  val of_string : string -> t
  val of_bigarray : ('a, 'b, Bigarray.c_layout) Bigarray.Array1.t -> t
  val of_io :
    device ->
    (module Rig_edge.Io with type region = 'r) ->
    'r -> access:access -> int -> t
  val view : t -> first:int -> length:int -> t
  val borrow : device -> t -> t option
  val unborrow : ?why:string -> t -> bool
  val free : ?why:string -> t -> bool

  val device : t -> device
  val length : t -> int
  val access : t -> access
  val dead : t -> string option
  val spans : t -> bool
  val overlaps : t -> t -> bool
  val share_byte : t -> t -> bool
  val is_borrowed : t -> bool
  val aligned : t -> at:int -> int -> bool
  val offset : t -> int
  val dma : t -> fn:string -> (dma, string) result
  val handle : t -> nativeint
end
```

- `create d n` allocates `n` bytes of `d`'s memory. `n < 0` raises. An empty
  buffer allocates nothing. A non-empty one starts on `d`'s alignment; a
  host buffer of at least `Buffer.paged_from` bytes (64 KiB, or 4 pages) starts
  on a page, so driver devices can `borrow` it.
- `of_string` and `of_bigarray` make a host buffer. `of_bigarray` does not
  copy: it keeps the array reachable, and its memory is outside the claims.
  Wrap an array once and share the buffer through `view`/`borrow`; two calls
  over the same bytes are two allocations and rig does not order work between
  them.
- `of_io d (module I) r ~access n` wraps the `n` bytes of a region `r` of the
  io library `I`. The region's memory is outside the claims.
- `view b ~first ~length` is a range of `b`'s bytes. It shares the
  allocation's stamps and claims, so work through it is work on the
  allocation.
- `borrow d b` maps `b`'s memory on `d`, or is `None` if `d` cannot map it
  (`Rig.reaches`, or off-page host memory). It shares the stamps and claims.
  `unborrow b` ends a borrow early when no claim or hold keeps it.
- `free b` tries to return the memory early. It is `false`, changing
  nothing, if `b` does not span its memory, another claim holds it, it is
  outside the claims, or it admits only `Read`. Otherwise every buffer over
  the memory is dead with `why`, and the memory returns once work using it
  is done.

Compare buffers with `==`. Polymorphic comparison does not look at bytes:
`compare` terminates with an order that says nothing about contents, and `=`
raises for two buffers of one device and finds buffers of different devices
unequal. `overlaps` compares words (`Rig.word` = 4 bytes); `share_byte`
compares bytes, which a copy refuses. `Hashtbl.hash` depends on addresses and
state, which can change while a buffer lives.

`Buffer.dead b` is `Some why` for a dead buffer. A call that takes a dead
buffer raises `Invalid_argument`.

`Buffer.dma b ~fn` exports the allocation as `Bus (addr, bytes) list` or
`Dmabuf { fd; offset }` for another PCI function `fn` (such as a NIC).
`Buffer.handle b` returns the driver's nativeint object (e.g. `MTLBuffer`,
device/host address).

## Host access

```ocaml
val wait : t -> access -> unit
val reached : t -> access -> bool
val read :
  t -> ('a, 'b) Bigarray.kind
  -> (('a, 'b, Bigarray.c_layout) Bigarray.Array1.t -> 'c) -> 'c
val write :
  t -> ('a, 'b) Bigarray.kind
  -> (('a, 'b, Bigarray.c_layout) Bigarray.Array1.t -> 'c) -> 'c
val export :
  t -> ('a, 'b) Bigarray.kind
  -> ('a, 'b, Bigarray.c_layout) Bigarray.Array1.t
```

- `Buffer.wait b Read` waits for every device's last write of the memory.
  `wait b Read_write` waits for every use.
- `read b k f` takes a read claim, waits for every last write, and calls `f`
  on the memory as a bigarray. `f` must not write through the array and must
  not keep it after it returns.
- `write b k f` takes a read claim, waits for every use, and calls `f` on the
  memory. For `Mapped` memory, `write` flushes stores made by the calling
  thread when `f` returns or raises. `b` must admit writes.
- `export b k` hands out the array for good (host memory only). From then on
  the memory is outside the claims, the caller orders access, and the array
  reads without a loss check.

`Buffer.read` and `write` need memory the host addresses (`write` also accepts
`Mapped` memory). For device-only memory, use `blit_to_bytes`,
`blit_from_string`, or `copy`.

## Copies and fills

```ocaml
type box = {
  src_offset : int;
  dst_offset : int;
  width : int;
  rows : int;
  src_pitch : int;
  dst_pitch : int;
}
val row : ?src_offset:int -> ?dst_offset:int -> int -> box
val submit_copy : ?waits:Point.t array -> src:t -> dst:t -> box array -> Point.t
val copy : src:t -> dst:t -> unit
val blit_from_string : string -> int -> t -> int -> int -> unit
val blit_to_bytes : t -> int -> bytes -> int -> int -> unit
val submit_fill : ?waits:Point.t array -> t -> char -> Point.t
val fill : t -> char -> unit
```

`copy ~src ~dst` copies all bytes of `src` into `dst` and returns once they
are there (`submit_copy ~src ~dst [| row (length src) |]` plus a wait).
`submit_copy` copies 2D strided boxes in order asynchronously where a device's
copy engine runs it, returning a `Point.t`. The buffers must share no byte
(`share_byte`), and `dst` must admit writes.

`blit_to_bytes` copies out of memory the host does not address. Copies between
host memory and device memory that is not borrowed go through staging memory
(synchronous on the host side); borrowing host memory once makes repeated copies
direct.

## Claims, taking and keeping

A donation writes a result over memory an argument no longer needs. A claim
records that something reads an allocation, so a donation writes only memory
nothing else reads.

```ocaml
val share   : t -> unit
type keep
val keep    : t list -> keep
val release : keep -> unit
val take    : why:string -> t list -> t list option
```

- `Buffer.read`, `Buffer.write`, `submit`, and copies/blits/fills hold a read
  claim while they run.
- `Buffer.keep bs` claims the memory of `bs` across calls until `Buffer.release k`
  or `k` is collected and drained.
- `Buffer.share b` puts `b`'s memory outside the claims for good (for values
  whose readers claims do not track, like `export`, `of_bigarray`, `of_io`,
  `dma`).
- `Buffer.take ~why bs` takes every buffer in `bs` atomically, or none. It
  returns `Some bs'` if each buffer spans its memory, nothing claims or keeps
  it, it is inside the claims, and it admits writes. Every earlier buffer over
  that memory becomes dead with `why`, and `bs'` holds one live writable
  buffer per memory in `bs`'s order.

Application code rarely calls these directly; `Nx.donate` and `Rune.jit` use
`Buffer.take` underneath.

## Submissions

A submission is prepared work on one device: parts, refs and fixed memory.
`Submission.make` prepares the work once; `Rig.submit` runs it with one
buffer per slot and one `Submission.args` per launch or fill part.

```ocaml
module Submission : sig
  type device := t
  type t
  type ref
  val read      : int -> at:int -> ref
  val write     : int -> at:int -> ref
  val unordered : int -> at:int -> ref
  val entry     : Image.func -> at:int -> ref

  type part
  type side = Slot of int | Buffer of Buffer.t
  val copy   : src:side -> dst:side -> part
  val launch : ?refs:ref array -> ?label:string -> Image.func -> params:int -> part
  val fill   : ?refs:ref array -> nativeint -> params:int -> part
  val words  : Buffer.t -> part

  val make    : ?keep:'a -> ?fixed:(Buffer.t * access) list -> device -> part array -> t
  val address : t -> Buffer.t -> int

  type args = {
    groups  : int * int * int;
    threads : int * int * int;
    shared  : int;
    params  : Bytes.t;
  }
end

val submit :
  ?waits:Point.t array ->
  Submission.t ->
  buffers:Buffer.t array ->
  args:Submission.args array ->
  Point.t
```

### Refs

A ref places a value in 8 parameter bytes at `at` when the work runs. `at`
must be a multiple of 8 and its 8 bytes must lie within the part's parameters;
two refs of a part must not share an `at`.

- `read slot ~at` — the work reads the buffer at that slot.
- `write slot ~at` — the work reads and writes it; the buffer must admit
  writes.
- `unordered slot ~at` — the work reads and writes it at any time, ordered
  only by device order.
- `entry fn ~at` — the 8 bytes hold the value by which the device refers to
  `fn` (`Image.entry`). The submission keeps `fn` reachable.

The 8 bytes of a buffer ref hold a byte offset (from `args.params`) into the
slot's buffer; when the work runs they hold that offset plus the buffer's
address as the device addresses it. If `args.params` is shorter than `params`,
bytes beyond `args.params` read as `0`, so an offset of `0` needs no bytes in
`args.params`. Through a buffer ref the work may address only the words that
hold that buffer's bytes, and write them only through `write` or `unordered`.

### Parts

- `copy ~src ~dst` copies one buffer into another. An end is `Slot i` or
  `Buffer b` (a fixed buffer).
- `launch ?refs ?label fn ~params` launches an image function with `params`
  bytes of parameters (`label` names the launch in `Rig.Profile`).
- `fill ?refs f ~params` calls a C function at `f` from the driver's submit.
- `words b` places 32-bit queue words from a host-addressed buffer `b`. It
  follows every earlier part, and later parts on its queue follow it.

`Submission.make ~keep ~fixed d parts` prepares the parts once. `~keep` is a
value the work uses beyond memory (e.g. an indirect command buffer); the
submission keeps it reachable. `~fixed` is the submission's fixed memory.
`make` reads the parts once and no buffer bytes. Its slots are `0` to `n - 1`,
where `n` is one more than the highest slot named. `Submission.address s b`
returns the device address of fixed buffer `b` to write into `params` or
argument buffers.

### Submitting

`submit ?waits s ~buffers ~args` runs `s` once and returns its `Point.t`.
`buffers` holds one buffer per slot, and `args` holds one `Submission.args` per
launch or fill part in the order of `s`'s parts (pass `[||]` when there are no
launches or fills).

`submit` reads `buffers` and `args` once and copies `args` before returning,
so the caller can keep `args` and mutate `params` in place between submits
(zero allocation on steady-state submits). Any number of domains can submit `s`
concurrently with their own `args`.

Raises `Invalid_argument` for an invalid submission or submit (dead buffer,
wrong slot/args count, a write through a `Read` buffer, a copy whose ends
differ in length or share a byte, a ref into handle-only memory, grid/threads
exceeding device/function limits), `Out_of_memory` if queues must grow and the
device has no memory, and `Lost`.

### Example: a kernel launch on a software device or GPU

```ocaml
open Rig

let () =
  let d = Result.get_ok (software "example") in
  let src = Buffer.create d 4 in
  let dst = Buffer.create d 4 in
  Buffer.write src Bigarray.int32 (fun a -> a.{0} <- 42l);
  let s =
    Submission.(make d [| copy ~src:(Buffer src) ~dst:(Buffer dst) |])
  in
  let done_ = submit s ~buffers:[||] ~args:[||] in
  Point.wait done_;
  Buffer.read dst Bigarray.int32 (fun a -> Printf.printf "copied %ld\n" a.{0})
```

## Images

```ocaml
module Image : sig
  type t
  type device := t
  type func
  val load    : device -> string -> (t, string) result
  val links   : device -> bool
  val device  : t -> device
  val resolve : t -> string -> func option
  val prepare : t -> string -> unit
  val name    : func -> string
  val image   : func -> t
  val params  : func -> int option
  val threads : func -> int option
  val entry   : func -> int
end
```

`load d binary` loads a binary in the device's format: a metallib on Apple,
PTX or cubin/fatbin on NVIDIA, a code object on AMD, a relocatable ELF object
(`ET_REL`) for `Rig.host` or `Rig.software`. Each call loads the binary again,
so each image's module variables are its own (host objects share one link).
`links d` is true when `d` is a host or software device on a supported host ISA
(`x86_64`, `arm64`). `resolve i "name"` finds a function and makes it ready to
launch. `prepare i "name"` starts making it ready without waiting; the next
`resolve` waits for it.

## The Nx and Rune boundary

An Nx value is backed by `Nx_array` values over `Rig.Buffer.t`:

```ocaml
Nx_array.buffer : ('v, 's) Nx_array.t -> Rig.Buffer.t
Nx_array.layout : ('v, 's) Nx_array.t -> Nx_array.Layout.t
Nx_array.dtype  : ('v, 's) Nx_array.t -> ('v, 's) Nx.Dtype.t
Nx.Repr         (* crossing between Nx values and Nx_array *)
```

Application code should not need these. What matters:

- `Nx.devices ?kernels ds` mints a set. Without `~kernels`, a set whose devices
  all satisfy `Rig.runs_on_host` computes eagerly through `nx.cpu`; any other
  set has no eager kernels (creations are made on the host and placed; every
  other eager operation raises). Pass `~kernels:(module Nx_cuda)` (`sm_89`),
  `~kernels:(module Nx_amd)` (RDNA4), or `~kernels:(module Nx_metal)` (Apple7+)
  when `computes_on d` holds.
- `Rune.jit` compiles through tolk and runs on the device, whether or not the
  set has eager kernels. Its results lie where eager computation would place
  them.
- When targeting sets without eager kernels, initialise on the host and cross
  at the jitted boundary. Place parameters, state, data and keys just before
  the first jitted call; a jitted step returns device values, so a recursive
  training loop keeps them there.
- `Nx.place` moves a value. Across sets it changes the brand; onto `Nx.Host` it
  waits on the source set; elsewhere it returns as `Buffer.submit_copy` returns.
  Each device holds its window over the source's memory where `Rig.reaches`
  allows without copying, otherwise a copy.
- `Nx.donate` and a jitted call's donation use `Buffer.take` underneath. `Nx.donate x`
  immediately ends `x` (`Nx.Prim.dead x` is `Some "donated"`), returning a
  handle. The result may take the donated argument's memory when dtype, element
  count and placement match, no check reads the argument, and the result reads
  it at each element's own index. A donated argument whose memory another value
  shares, or that is a view off 16 bytes or out of C order, lends nothing.
- `Nx.check` on a non-host set is computed with the work and raises at the next
  wait on that set (`Nx.sync`, `Nx.wait_checks`, or a host read).
- A device lost while it runs a value's work raises `Rig.Lost` at the next use
  of the memory that work wrote: an operation or submit that reads it, a wait,
  or a read.
