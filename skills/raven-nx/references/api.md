# Nx API catalogue

Signatures are abbreviated: `t` is `('v,'s,'d) Nx.t`, `host t` is
`('v,'s,Nx.host) Nx.t`, `p` is a placement, `dt` a dtype. Read `nx.mli` for
the contract, error cases and numerical bounds.

## Types and dtypes

```ocaml
type (!'v, !'s, +!'d) t
type ('v, 's) dtype = ('v, 's) Dtype.t
type 'd float32_t = (float, Dtype.float32_elt, 'd) t
type 'd float64_t | 'd float16_t | 'd bfloat16_t
type 'd int64_t | 'd int32_t | 'd int16_t | 'd int8_t
type 'd uint64_t | 'd uint32_t | 'd uint16_t | 'd uint8_t
type 'd bool_t | 'd bit_t
type 'd complex128_t | 'd complex64_t
type 'd packed = P : ('v,'s,'d) t -> 'd packed
```

Dtype values: `float64 float32 float16 bfloat16 int64 int32 int16 int8
uint64 uint32 uint16 uint8 bool bit complex128 complex64 float8_e4m3fn
float8_e5m2 float4_e2m1fn int4 uint4`.

```ocaml
Nx.Dtype.name : ('v,'s) dtype -> string
Nx.Dtype.is : 'k kind -> ('v,'s) dtype -> bool  (* Float | Complex | Signed | Unsigned | Boolean *)
Nx.Dtype.of_float : ('v,'s) dtype -> float -> 'v
Nx.unpack : ('v,'s) dtype -> 'd packed -> ('v,'s,'d) t
```

## Metadata

```ocaml
val shape     : t -> int array
val dtype     : t -> ('v,'s) dtype
val ndim      : t -> int
val dim       : int -> t -> int
val numel     : t -> int
val nbytes    : t -> int
val placement : t -> 'd Placement.t
val beside    : t -> 'd Placement.t
```

## Device sets

```ocaml
type host
module Devices : sig
  type +'d t
  val to_list : 'd t -> Rig.t list
  val has_kernels : 'd t -> bool
end
val devices : ?kernels:(module Nx_kernel.S) -> Rig.t list -> (module Devices)

module Host : sig
  include Devices with type d = host
  val read : ('v,'s,host) t -> (('v,'s,Bigarray.c_layout) Bigarray.Array1.t -> 'a) -> 'a
  val wrap : int array -> ('v,'s,Bigarray.c_layout) Bigarray.Array1.t -> ('v,'s,host) t
end

module Placement : sig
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
  val same     : 'd t -> 'e t -> ('d,'e) Type.eq option
  val pp       : Format.formatter -> 'd t -> unit
end
module Mesh : sig
  val v : 'd Devices.t -> (string * int) list -> 'd t
end

val place       : 'e Placement.t -> t -> ('v,'s,'e) t
val sync        : t -> unit
val wait_checks : unit -> unit
val composite   : by:string -> 'd arg list -> (unit -> 'a) -> 'a
```

## Creation

Host forms (`... host t`), each with `_at p` and `_like` counterparts:

```ocaml
zeros     dt shape
ones      dt shape
full      dt shape v
scalar    dt v
arange    dt start stop step          (* ints *)
arange_f  dt start stop step          (* floats *)
linspace  dt ?endpoint start stop n
logspace  dt ?endpoint ?base start stop n
geomspace dt ?endpoint start stop n
eye       ?m ?k dt n
create    dt shape values             (* 'v array, C order *)
init      dt shape (int array -> 'v)
map_item  ('v -> 'v) t                (* host only, not traceable *)
of_bigarray genarray
copy      t
donate    t                           (* ends t immediately, returns handle *)
```

`_like` forms: `zeros_like`, `ones_like`, `full_like`, `scalar_like`.

Random creation (`Nx.Rng`) has `_at` forms taking `?key` for the host samplers
`normal`, `uniform`, `exponential`, `gumbel`, `bits`, `permutation`, `fftfreq`,
`rfftfreq`, `hann`:

```ocaml
normal ?key dt shape        normal_at p ?key dt shape
uniform ...                 uniform_at ...
```

Parameterised samplers draw where their parameter tensors lie:
`randint`, `bernoulli`, `gamma`, `beta`, `von_mises`, `poisson`, `binomial`,
`truncated_normal`, `dirichlet`, `categorical`. `permute ~n i` is a keyed
bijection of `[0, n)`.

Key operations: `key`, `of_tensor`, `to_tensor`, `reshape`, `place`,
`placement`, `walk`, `ptree`, `split`, `split_batch`, `fold_in`,
`fold_in_tensor`, `with_key`, `refusing`, `next_key`.

## Reads and display

```ocaml
val to_array    : t -> 'v array
val item        : int list -> t -> 'v
val to_bigarray : ('v,'s) Bigarray.kind -> t -> genarray
val to_string   : t -> string
val print       : t -> unit
val pp          : Format.formatter -> t -> unit
val pp_shape    : Format.formatter -> int array -> unit
val pp_dtype    : Format.formatter -> ('v,'s) dtype -> unit
```

Reads wait on the set and copy to the host. `item` of a traced value raises
(unless twinned inside its interpretation). `Host.read` reads C-contiguous
host data without copying.

## Movement

```ocaml
val reshape          : int array -> t -> t
val broadcast_to     : int array -> t -> t
val broadcast_shapes : int array list -> int array
val broadcast_arrays : t list -> t list
val meshgrid         : indexing:[ `Xy | `Ij ] -> t list -> t list
val squeeze          : ?axes:int list -> t -> t
val unsqueeze        : axes:int list -> t -> t
val flatten          : ?start_dim:int -> ?end_dim:int -> t -> t
val transpose        : ?axes:int list -> t -> t
val moveaxis         : int -> int -> t -> t
val swapaxes         : int -> int -> t -> t
val flip             : ?axes:int list -> t -> t
val sliding_window   : ?axis:int -> window:int -> ?step:int -> t -> t
val split            : axis:int -> int -> t -> t list
val split_at         : axis:int -> int list -> t -> t list
val concatenate      : axis:int -> t list -> t
val stack            : ?axis:int -> t list -> t
val pad              : (int * int) array -> 'v -> t -> t
val extend           : ?axis:int -> extension -> int * int -> t -> t
val extension_index  : [< `Zero | `Replicate | `Symmetric_whole | `Symmetric_half | `Periodic ] -> int -> 'd int64_t -> 'd int64_t
val roll             : ?axis:int -> int -> t -> t
val tile             : int array -> t -> t
val repeat           : ?axis:int -> int -> t -> t
```

## Indexing and updates

```ocaml
type 'd index =
  | I of int
  | L of int list
  | T of 'd int64_t
  | R of int * int
  | Rs of int * int * int
  | A
  | N
  | D of 'd int64_t * int
  | M of 'd bool_t

val slice           : 'd index list -> t -> t
val get             : int list -> t -> t
val take            : ?axis:int -> 'd int64_t -> t -> t
val take_along_axis : axis:int -> 'd int64_t -> t -> t
val set             : 'd index list -> t -> t -> t          (* set idx v x *)
val scatter         : ?combine:combine -> axis:int -> 'd int64_t -> t -> t -> t
type combine = Set | Add | Max | Min
val unravel_index   : 'd int64_t -> int array -> 'd int64_t list
```

Infix shorthand: `x.%{p}` is `get p x`, `x.${idx}` is `slice idx x`.

## Elementwise arithmetic

```ocaml
add sub mul div mod_ pow fma lerp
add_s sub_s mul_s div_s pow_s mod_s rsub_s rdiv_s rpow_s
maximum minimum maximum_s minimum_s
neg square recip abs sign
sqrt rsqrt hypot exp exp2 expm1 log log2 log10 log1p
sin sinc cos tan asin acos atan atan2
sinh cosh tanh asinh acosh atanh
erf erfc erfinv ndtr log_ndtr ndtri lgamma digamma lbeta
gammainc gammaincc log_gammainc log_gammaincc gammaincinv gammainccinv
betainc betaincc log_betainc log_betaincc betaincinv betainccinv
i0e i1e
floor ceil round roundeven trunc
real imag magnitude angle complex conjugate
equal not_equal less less_equal greater greater_equal array_equal
equal_s not_equal_s less_s less_equal_s greater_s greater_equal_s
bitwise_and bitwise_or bitwise_xor bitwise_not lshift rshift
logical_and logical_or logical_xor logical_not
isnan isinf isfinite
clamp : ?min:'v -> ?max:'v -> t -> t
nan_to_num : ?nan:float -> ?posinf:float -> ?neginf:float -> t -> t
where : 'd bool_t -> t -> t -> t
cast : ('w,'r) dtype -> t -> ('w,'r,'d) t
bitcast : ('w,'r) dtype -> t -> ('w,'r,'d) t
```

`Nx.relu` is not in `Nx`; activations live in Kaun. The lab's one-line ReLU is
`maximum x (zeros_like x)`.

## Reductions and activations

```ocaml
sum prod max min mean all any count
argmax argmin                        (* ?axis ?keepdims -> 'd int64_t *)
var std                              (* ?axes ?keepdims ?ddof *)
logsumexp logmeanexp
cumsum cumprod cummax cummin logcumsumexp
ewma                                 (* ?axis ~alpha *)
sigmoid softplus
softmax log_softmax                  (* ?axes ?scale ?where *)
rms_norm                             (* ?axes ?eps ?scale *)
standardize                          (* ?axes ?eps ?scale ?shift *)
associative_scan ?axis s f x
```

A reduction's `~axes` is a list. `argmax`/`argmin` and scans take `~axis`.

## Order, search, windows, segments

```ocaml
sort ?descending ?axis x             (* t * 'd int64_t *)
argsort ?descending ?axis x
top_k ~k ?axis x
order_key kd x
lexsort keys
searchsorted ~side s v
searchsorted_along_axis ~axis ~side s v
positions ?size c
argwhere ?size t
nonzero ?size t
extract ?size ?fill c x
unique ?size keys                    (* 'd groups *)
quantile ?axis qs x
histogram dims
weighted_histogram ~weights dims

one_hot ~num_classes i
extract_patches ~kernel_size ~stride ~dilation ~padding x
combine_patches ~output_size ~kernel_size ~stride ~dilation ~padding p
correlate ?padding x kernel
reduce_segments combine ~segments ids x
map_segments ~segments ids f x
reduce_ranges combine ~lo ~hi x
moments_ranges ~lo ~hi x
```

## Linear algebra and FFT

```ocaml
matmul ?sum a b                      (* Infix *@ *)
dot ?sum a b
inner ?sum a b
tensordot ?axes ?sum a b
vdot ?sum a b
outer a b
vecdot ?axis ?sum a b
kron a b
multi_dot xs
matmul_segments ?sum ids x w         (* routed experts *)
contract ?sizes ?init ?sum dt pattern a b
einsum ?sizes ?sum pattern tensors
rearrange ?sizes pattern x
Pattern.v : string -> Pattern.t
Pattern.inverse : Pattern.t -> Pattern.t

conv ?init ?stride ?padding ?dilation ?groups x w
conv_transpose ?init ?stride ?padding ?dilation ?groups x w
ceil_padding ?stride ?dilation ~kernel_size s

type ('v,'s,'d) kv =
  | Dense of { k : ('v,'s,'d) t; v : ('v,'s,'d) t }
  | Paged of { k : ('v,'s,'d) t; v : ('v,'s,'d) t; table : 'd int64_t }
val causal : 'd pair -> 'd bool_t
val attention :
  ?scale:float -> ?lengths:'d int64_t ->
  ?mask:('d pair -> 'd bool_t) ->
  ?score:('d pair -> (float,'a,'d) t -> (float,'a,'d) t) ->
  ?keep:('d pair -> 'd bool_t) ->
  acc:(float,'a) dtype -> kv:('v,'s,'d) kv -> ('v,'s,'d) t ->
  ('v,'s,'d) t * (float,'a,'d) t

matrix_transpose a
matrix_power a n
tril ?k a | triu ?k a
diagonal ?offset ?axis1 ?axis2 a
trace ?offset a
diag ?k a
eye ?m ?k dt n

cholesky ?triangle a
qr ?factors a                        (* (q, r) *)
lu a                                 (* (perm, l, u) *)
svd ?factors dt a                    (* (u, s, vh) *)
svdvals dt a
eigh ?triangle dt a                  (* (w, v) *)
eigvalsh ?triangle dt a
eig dt a | eigvals dt a
det a
slogdet dt a                         (* (sign, logabs) *)
solve a b
solve_triangular ?triangle ?transpose ?unit_diagonal? a b (* ?unit_diag *)
inv a
lstsq ?rtol dt a b                   (* (x, residuals, rank, s) *)
pinv ?rtol ?hermitian a
vector_norm dt ?ord ?axes ?keepdims x
matrix_norm dt ?ord ?keepdims x
matrix_rank ?rtol a
cond dt ?p a

fft ?axes ?s ?norm x | ifft ?axes ?s ?norm x
zoom_fft ?axis ~start ~step m x
rfft dt ?axes ?s ?norm x | irfft dt ?axes ?s ?norm x
hfft dt ?axes ?s ?norm z | ihfft dt ?axes ?s ?norm x
dct ?type_ ?axes ?norm x | idct ?type_ ?axes ?norm x
dst ?type_ ?axes ?norm x | idst ?type_ ?axes ?norm x
fftfreq dt ?d n | rfftfreq dt ?d n | hann dt n
fftshift ?axes x | ifftshift ?axes x
stft dt ~window ?step ?win x | istft dt ~window ?step ?win ?length z
```

Note: `solve_triangular` uses `?unit_diag:bool` (and `triangle = Lower | Upper`,
`factors = Reduced | Complete`, `transpose = Transpose | Adjoint`).

`~sum:true` on `matmul`, `dot`, `matmul_segments`, `inner`, `tensordot`,
`vdot`, `vecdot`, `contract` or `einsum` leaves a product whose summed axis
is cut across devices as a sum (`Placement.partial`); `Nx.place` onto a
placement that is no sum closes it.

## Infix

```ocaml
module Infix : sig
  val ( + ) ( - ) ( * ) ( / ) ( ** ) ( ~- ) : t -> t -> t
  val ( +$ ) ( -$ ) ( *$ ) ( /$ ) ( **$ ) : t -> 'v -> t
  val ( *@ ) : t -> t -> t
  val ( = ) ( <> ) ( < ) ( <= ) ( > ) ( >= ) : t -> t -> 'd bool_t
  val ( =$ ) ( <>$ ) ( <$ ) ( <=$ ) ( >$ ) ( >=$ ) : t -> 'v -> 'd bool_t
  val ( && ) ( || ) : 'd bool_t -> 'd bool_t -> 'd bool_t
  val ( .%{} ) : t -> int list -> t
  val ( .${} ) : t -> 'd index list -> t
  val ( land ) ( lor ) ( lxor ) : t -> t -> t
end
```

`&&` and `||` compute both operands. Use `where` or `Rune.cond` for a real
branch.

## Checks

```ocaml
val check :
  ('a,'d) Ptree.t -> 'd bool_t -> 'a -> (int array -> 'a -> exn) -> unit
```

Raises `fail i d` at the first failing element in C order. On the host it
raises at the call; on another set at the next wait on that set.

## Host and compiler interop

```ocaml
Nx_array       (* the array without the placement layer: layout, buffer *)
Nx.Repr        (* of_array, unsafe_of_array, array, read, of_shards, unsafe_of_shards, shards, layouts *)
Nx.Prim        (* interpretation, traced, twinned, eval, dead, outputs, Consumer *)
Nx_kernel.S    (* the contract a kernel library implements *)
Nx_cpu         (* kernels for host memory, library nx.cpu *)
Nx_cuda        (* kernels for NVIDIA sm_89, library nx.cuda *)
Nx_amd         (* kernels for AMD RDNA4, library nx.amd *)
Nx_metal       (* kernels for Apple Apple7+, library nx.metal *)
```
