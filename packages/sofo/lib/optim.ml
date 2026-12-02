(*---------------------------------------------------------------------------
  Copyright (c) 2026 The SOFO authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The SOFO update (Algorithm 1, lines 10–12), vega-flavoured: pure functions
   over parameter structures, a state that is nothing but the direction stream
   and an iteration counter, and hyperparameters passed per step.

   Two halves, and the split is forced by the hardware rather than chosen:

   - the *sketching* half is differentiable and compiles, so [sketch_jit]
     wraps the (key, aux, params) → (loss, c, C, G̃, Θ, gram, Q) computation in
     [Rune.jit]. The whitening transform Q = (ΘᵀΘ)^{-1/2} is computed there, by
     Newton–Schulz — matmuls of order k and no factorization — so the eager
     solve that follows receives an already-orthonormal basis;
   - the *update* half needs the eigendecomposition of the whitened sketched
     GGN, which is the one thing worth neither compiling nor copying. Raven
     lowers
     [Nx.eigh] under [Rune.jit] to Jacobi rotations, while every eager backend
     carries a blocked routine instead — LAPACK's on the host, and on a GPU
     Jacobi only up to order 32, bidiagonalization and QR past it (measured in
     [doc/jit-solve.md]). So the solve runs eagerly at O(k³) — negligible
     against a model with P ≫ k parameters, which is the algorithm's whole
     premise — where the sketch ran, and only k-sized numbers cross to the host
     when that set computes with no kernels. The step on the parameters is
     compiled again, where they live.

   Everything here is a pure function of values. The only state is [state]: the
   key the directions are drawn from, carried as an int32 tensor so it can ride
   a compiled step as an ordinary input leaf, and the iteration counter, which
   stays on the host because it only ever feeds key derivation and schedules.
   An iteration consumes that state and produces its successor, so [step] and
   [update] return the two together and a loop threads one state rather than
   remembering to derive the next one. *)

open Nx

type damping =
  [ `Absolute of float
  | `Relative_from_top of float
  | `Relative_from_bottom of float
  ]

type preconditioner =
  [ `Inverse
  | `Inverse_sqrt
  | `Pseudoinverse
  ]

type state =
  { key : Nx.host Nx.Rng.key
    (* The stream Θ is drawn from. A tensor, not an OCaml value: it is what a
       compiled sketch step takes as an input, and what makes each replay draw
       fresh directions from one compilation. *)
  ; step : int (* Iterations completed; the counter key derivation folds in. *)
  }

let init ?key () =
  { key =
      (match key with
       | Some k -> k
       | None -> Nx.Rng.next_key ())
  ; step = 0
  }

(* The next state's key is a subkey of this one indexed by the iteration, so a
   run is reproducible from its first key alone and no two steps share a draw. *)
let next st = { key = Nx.Rng.fold_in st.key st.step; step = st.step + 1 }

(* ── directions and their contraction ────────────────────────────────────── *)

(* [columns rows] is the transpose of a list of equal-length lists. It is how
   [tangents] visits the same leaf of every tangent. *)
let rec columns : 'd Nx.packed list list -> 'd Nx.packed list list = function
  | [] -> []
  | rows ->
    (match rows with
     | [] :: _ -> []
     | _ -> List.map List.hd rows :: columns (List.map List.tl rows))

(* [stack_column leaves] stacks one leaf of each tangent on a new leading axis.
   The first tangent fixes the dtype, as [Nx.stack] requires one; a later leaf
   of another float dtype is cast to it, so a list of tangents may mix the
   dtypes the caller computed them in. *)
let stack_column : 'd Nx.packed list -> 'd Nx.packed = function
  | [] -> invalid_arg "Sofo.Optim.tangents: a tangent has no tensor leaf"
  | P first :: rest ->
    let rec go acc = function
      | [] -> P (Nx.stack (List.rev acc))
      | P x :: xs -> go (Nx.cast (Nx.dtype first) x :: acc) xs
    in
    go [ first ] rest

let tangents (type p d) (structure : (p, d) Nx.Ptree.t) (ts : p list) : p =
  match ts with
  | [] -> invalid_arg "Sofo.Optim.tangents: at least one tangent is required"
  | first :: _ ->
    let leaves t = fst (Nx.Ptree.flatten structure t) in
    let stacked = List.map stack_column (columns (List.map leaves ts)) in
    Nx.Ptree.rebuild structure ~like:first stacked

(* [custom_lanes structure params custom] is the number of lanes in [custom],
   checking that every float leaf is a parameter leaf with a lane axis in
   front. Leaves that cannot carry a direction are ignored: their lanes are
   zero in the completed set. *)
let custom_lanes (type p d) (structure : (p, d) Nx.Ptree.t) (params : p) (custom : p)
  : int
  =
  let ps, _ = Nx.Ptree.flatten structure params in
  let cs, _ = Nx.Ptree.flatten structure custom in
  let rec go lanes ps cs =
    match ps, cs with
    | [], [] -> Option.value lanes ~default:0
    | P p :: ps, P c :: cs ->
      if Nx.Dtype.is Nx.Dtype.Float (Nx.dtype p)
      then (
        let p_shape = Nx.shape p in
        let c_shape = Nx.shape c in
        if Array.length c_shape <> Array.length p_shape + 1
        then
          invalid_arg
            (Format.asprintf
               "Sofo.Optim.directions: a custom tangent leaf has shape %a, expected a \
                lane axis in front of %a"
               pp_shape
               c_shape
               pp_shape
               p_shape);
        let lanes_here = c_shape.(0) in
        Array.iteri
          (fun i d ->
             if d <> p_shape.(i)
             then
               invalid_arg
                 (Format.asprintf
                    "Sofo.Optim.directions: a custom tangent leaf has shape %a, expected \
                     a lane axis in front of %a"
                    pp_shape
                    c_shape
                    pp_shape
                    p_shape))
          (Array.sub c_shape 1 (Array.length p_shape));
        let lanes =
          match lanes with
          | None -> Some lanes_here
          | Some lanes when lanes = lanes_here -> Some lanes
          | Some lanes ->
            invalid_arg
              (Printf.sprintf
                 "Sofo.Optim.directions: custom tangent leaves disagree on the number of \
                  lanes (%d and %d)"
                 lanes
                 lanes_here)
        in
        go lanes ps cs)
      else go lanes ps cs
    | _ ->
      invalid_arg
        "Sofo.Optim.directions: the custom tangents do not follow the parameter structure"
  in
  go None ps cs

(* The number of parameters that can carry a direction. Leaves that cannot —
   an RNG key, an index, a counter — have zero lanes and contribute no
   curvature, so they do not enlarge the subspace. *)
let parameter_count (type p d) (structure : (p, d) Nx.Ptree.t) (params : p) : int =
  Nx.Ptree.fold
    structure
    (fun _ leaf total ->
       if Nx.Dtype.is Nx.Dtype.Float (Nx.dtype leaf) then total + numel leaf else total)
    params
    0

(* [assemble ...] puts the custom lanes before the random ones, leaf by leaf,
   and gives leaves that cannot carry a direction [k] zero lanes. *)
let assemble (type p d) (structure : (p, d) Nx.Ptree.t) ~k ~params ~custom ~random : p =
  let ps, _ = Nx.Ptree.flatten structure params in
  let cs, _ = Nx.Ptree.flatten structure custom in
  let rs =
    match random with
    | None -> None
    | Some random -> Some (fst (Nx.Ptree.flatten structure random))
  in
  let rec go ps cs rs =
    match ps, cs with
    | [], [] ->
      (match rs with
       | None | Some [] -> []
       | Some (_ :: _) -> invalid_arg "Sofo.Optim.directions: too many random directions")
    | P p :: ps, P c :: cs ->
      let p_shape = Nx.shape p in
      let at = beside p in
      let make r =
        if Nx.Dtype.is Nx.Dtype.Float (Nx.dtype p)
        then (
          let c = Nx.place at c |> Nx.cast (Nx.dtype p) in
          match r with
          | None -> P c
          | Some r -> P (Nx.concatenate ~axis:0 [ c; r ]))
        else P (zeros_at at (Nx.dtype p) (Array.append [| k |] p_shape))
      in
      (match rs with
       | None -> make None :: go ps cs None
       | Some [] -> invalid_arg "Sofo.Optim.directions: too few random directions"
       | Some (P r :: rest) ->
         let r = Nx.cast (Nx.dtype p) r in
         make (Some r) :: go ps cs (Some rest))
    | _ ->
      invalid_arg
        "Sofo.Optim.directions: the custom tangents do not follow the parameter structure"
  in
  Nx.Ptree.rebuild structure ~like:params (go ps cs rs)

let directions
      (type p d)
      (structure : (p, d) Nx.Ptree.t)
      ?key
      ?(custom : p option)
      ~k
      (params : p)
  : p
  =
  (* A sketch cannot span more dimensions than the parameters that can carry a
     direction. Capping here keeps the Gram matrix full rank when a caller asks
     for more lanes than there are float parameters. *)
  let k = Int.min k (parameter_count structure params) in
  let random k =
    match key with
    | Some key -> Sketch.sample structure ~key ~k params
    | None ->
      Nx.Rng.with_key (Nx.Rng.next_key ()) (fun () -> Sketch.sample structure ~k params)
  in
  match custom with
  | None -> random k
  | Some custom ->
    let m = custom_lanes structure params custom in
    if m > k
    then
      invalid_arg
        (Printf.sprintf
           "Sofo.Optim.directions: %d custom tangents do not fit in k = %d"
           m
           k);
    if m = 0
    then random k
    else (
      let random = if m = k then None else Some (random (k - m)) in
      assemble structure ~k ~params ~custom ~random)

let apply (type p d) (structure : (p, d) Nx.Ptree.t) ~k (thetas : p) (z : d Nx.float64_t)
  : p
  =
  let z = reshape [| k |] z in
  Nx.Ptree.map
    structure
    (fun _ theta ->
       (* Leaves that cannot carry a direction — a key, an index, a counter —
          get the zero direction, as they do in the sampler. *)
       if Nx.Dtype.is Nx.Dtype.Float (Nx.dtype theta)
       then Sketch.contract z theta
       else
         zeros_at
           (beside theta)
           (Nx.dtype theta)
           (Array.sub (shape theta) 1 (Array.length (shape theta) - 1)))
    thetas

(* [params - lr * dw], leafwise, in each leaf's own dtype, for a scalar
   tensor [lr]: a tensor, so a compiled step takes a new rate as data. Non-float
   leaves are passed through untouched: their directions are zero, and a
   parameter that cannot carry one is not the optimizer's to move (vega's
   convention for the same leaves). *)
let shift
      (type p d)
      (structure : (p, d) Nx.Ptree.t)
      ~(lr : d Nx.float64_t)
      (params : p)
      (dw : p)
  : p
  =
  Nx.Ptree.map2
    structure
    (fun _ p d ->
       if Nx.Dtype.is Nx.Dtype.Float (Nx.dtype p)
       then Infix.(p - (d * cast (Nx.dtype d) lr))
       else p)
    params
    dw

(* ── whitening the sampled basis ─────────────────────────────────────────── *)

(* [gram structure ~k dirs] is Θ Θᵀ: the [k×k] Gram matrix of the tangents,
   accumulated leaf by leaf — each float leaf contributes its own outer product
   rather than a materialized [k×P] matrix. Leaves are promoted to float64
   first, so the matrix does not depend on the model's dtypes, and a leaf that
   cannot carry a direction is zero and contributes nothing. *)
let gram (type p d) (structure : (p, d) Nx.Ptree.t) ~k (dirs : p) : d Nx.float64_t =
  Nx.Ptree.fold
    structure
    (fun _ leaf z ->
       if Nx.Dtype.is Nx.Dtype.Float (Nx.dtype leaf)
       then (
         let m = reshape [| k; numel leaf / k |] (cast float64 leaf) in
         Infix.(z + (m *@ transpose m)))
       else z)
    dirs
    (zeros_at
       (Sketch.beside_first ~fn:"Sofo.Optim.gram" structure dirs)
       float64
       [| k; k |])

(* [spectrum z] is [(u, s, smax, smin)] for a symmetric matrix [z]: [z]'s
   singular vectors [u] and values [s], with the largest and smallest of [s].
   A symmetric matrix's singular values are its eigenvalues' magnitudes and its
   singular vectors are its eigenvectors, so [Nx.eigh] gives the factorization
   [Nx.svd] would, [z = u diag(±s) uᵀ], at about half the cost. Taking
   magnitudes keeps the SVD's semantics where rounding leaves an eigenvalue of
   a positive semi-definite matrix slightly negative.

   The extrema are 0-d tensors, not host floats: the solve runs where the
   matrix lies, and the only readers of [s_max] and [s_min] are the damping and
   the guards, which [Nx.check] answers where the matrix lies too — nothing
   here pulls a value across to build a message most steps never raise. *)
let spectrum (z : 'd Nx.float64_t) =
  let w, u = eigh float64 z in
  let s = abs w in
  u, s, max s, min s

(* The whitening transform Q = Z^{-1/2} of a Gram matrix: the matrix that turns
   the tangents a sketch was drawn along into an orthonormal basis. Q is the
   symmetric inverse square root [u s^{-1/2} uᵀ], so [Q G̃ Qᵀ] and the step's
   [Θ (Q z)] are the same change of basis. [coordinates] makes the same choice
   for the same reason.

   A rank-deficient Gram has no inverse square root and no arithmetic will
   produce one: some drawn lanes span nothing, which is a statement about [k]
   against the number of parameters, so it raises. *)
let inverse_sqrt (z : 'd Nx.float64_t) : 'd Nx.float64_t =
  let k = (shape z).(0) in
  let u, s, smax, smin = spectrum z in
  Nx.check
    Nx.Ptree.(pair tensor tensor)
    Infix.(smin > smax *$ 1e-12)
    (smin, smax)
    (fun _ (smin, smax) ->
       let smin = item [] smin
       and smax = item [] smax in
       invalid_arg
         (Printf.sprintf
            "Sofo.Optim: the drawn directions cannot be whitened — their Gram matrix is \
             rank-deficient (s_min/s_max = %.2g), so %d orthonormal directions do not \
             fit in what they span; whitening needs at least as many parameters that can \
             carry a direction as there are lanes."
            (if smax = 0.0 then 0.0 else smin /. smax)
            k));
  let inv_sqrt = rsqrt s in
  Infix.(u * reshape [| 1; k |] inv_sqrt *@ transpose u)

(* [inverse_sqrt_ns z] is the same transform by Newton–Schulz, for the path
   that compiles: [z] is factored by no one, and every step is a matmul of
   order k, so [sketch_jit] can return Q with the sketch instead of leaving the
   Gram to the eager solve. The iteration is the classical one for the inverse
   square root,

     X ← (3 X − X (X z X)) / 2,

   which converges to [z^{-1/2}] quadratically from any [X] with
   [X z X] in (0, 3). [X₀ = I / sqrt(‖z‖_∞)] puts it in (0, 1]: for a symmetric
   [z], the greatest absolute row sum bounds the spectral radius from above
   (Gershgorin), so no step can overshoot.

   The convergence rate is the basis's condition number, not the matrix's size:
   an eigenvalue [λ] resolves once [X]'s component for it has grown by
   [sqrt(‖z‖_∞ / λ)], which takes about [log(‖z‖_∞ / λ) / log(3/2)] steps and
   then a few quadratic ones. Sixteen steps whiten a Gaussian sketch to
   rounding — its Gram is well conditioned, condition
   ~((1+√(k/P))/(1−√(k/P)))², a few units at the widths the method uses — and
   leave a few 1e-4 at the cap, where a square draw is ill-conditioned. The
   check is the residual [‖Q z Q − I‖_∞], the only conditioning information the
   iteration has: it is ~1 for a rank-deficient basis (a dependent custom set),
   and it grows when the small end is unresolved, or when rounding breaks the
   iteration down at a condition number in the millions. The guard refuses that
   failure; the residual itself is what bounds the whitening's accuracy.

   The eager entry points keep {!inverse_sqrt}: there a factorization is exact,
   cheap and free of a step count, and [doc/jit-solve.md] records why a
   compiled one is not. The two agree to the residual the iteration is held
   to. *)
let inverse_sqrt_ns (z : 'd Nx.float64_t) : 'd Nx.float64_t =
  let k = (shape z).(0) in
  let at = beside z in
  let eye = eye_at at float64 k in
  let lambda = max (sum (abs z) ~axes:[ 1 ]) in
  Nx.check
    Nx.Ptree.tensor
    Infix.(lambda >$ 0.0)
    lambda
    (fun _ lambda ->
       invalid_arg
         (Printf.sprintf
            "Sofo.Optim: the drawn directions cannot be whitened — their Gram matrix is \
             zero (its greatest row sum is %g), so there is no basis to orthonormalize."
            (item [] lambda)));
  let steps = 16 in
  let rec iterate n q =
    if n = 0
    then q
    else (
      let qzq = Infix.(q *@ (z *@ q)) in
      iterate (n - 1) Infix.((q *$ 1.5) - (q *@ qzq *$ 0.5)))
  in
  let q0 = Infix.(eye * reshape [| 1; 1 |] (rsqrt lambda)) in
  let q = iterate steps q0 in
  (* The iteration preserves symmetry in exact arithmetic; rounding does not,
     and the solve reads [Q] on both sides. *)
  let q = Infix.((q + transpose q) *$ 0.5) in
  let residual = max (abs Infix.((q *@ (z *@ q)) - eye)) in
  Nx.check
    Nx.Ptree.tensor
    Infix.(residual <$ 1e-2)
    residual
    (fun _ residual ->
       let residual = item [] residual in
       invalid_arg
         (Printf.sprintf
            "Sofo.Optim: the drawn directions cannot be whitened by the Newton–Schulz \
             iteration — their Gram matrix is rank-deficient or too ill-conditioned for \
             %d steps (the residual ‖Q z Q − I‖ is %.2g). A Gaussian sketch needs k well \
             below the number of float parameters; a custom set must be linearly \
             independent, and not too nearly so."
            steps
            residual));
  q

(* ── the update (Alg. 1, lines 10–12) ────────────────────────────────────── *)

(* z = U (S + γ I)^{-p} Uᵀ C, from the spectrum of the sketched GGN, with γ set
   by the damping mode and p by the preconditioner (1, Alg. 1's; or 1/2, which
   caps what a poorly resolved direction can contribute). G̃ is symmetric
   positive semi-definite, so Algorithm 1's SVD is its eigendecomposition
   ([spectrum]).

   [gram] whitens before it solves. The sketched GGN is the curvature of the
   sampled subspace expressed in whatever basis the draw happened to produce,
   so it says what the loss does only once that basis is orthonormal:
   G̃ ← Q G̃ Qᵀ and C ← Q C with Q = (ΘᵀΘ)^{-1/2}, and the coordinates come back
   through Qᵀ so that [apply] of them is the step. The eager entry points own
   that factorization, because it is wanted once per step either way and it
   keeps [directions] a draw; the compiled path hands the transform in as [q],
   which [sketch_jit] computes by Newton–Schulz while the sketch runs.
   [q], when given, is used as is and [gram] is ignored. *)
let coordinates
      ?(damping : damping = `Relative_from_top 1e-6)
      ?(preconditioner : preconditioner = `Inverse)
      ?gram
      ?q
      (ggn : 'd Nx.float64_t)
      (c : 'd Nx.float64_t)
  : 'd Nx.float64_t
  =
  let k = (shape c).(0) in
  let q =
    match q with
    | Some _ -> q
    | None -> Option.map inverse_sqrt gram
  in
  let ggn =
    match q with
    | None -> ggn
    | Some q -> Infix.(q *@ (ggn *@ transpose q))
  in
  let c =
    match q with
    | None -> c
    | Some q -> Infix.(q *@ c)
  in
  let u, s, smax, smin = spectrum ggn in
  let vt = transpose u in
  let gamma =
    match damping with
    | `Absolute value -> scalar_like smin value
    | `Relative_from_top factor -> Infix.(smax *$ factor)
    | `Relative_from_bottom factor ->
      (* Damping from the bottom is relative to a scale the spectrum only has
         when every direction is resolved, so it needs [smin > 0] before it
         has one to be relative to. *)
      Nx.check
        Nx.Ptree.(pair tensor tensor)
        Infix.(smin >$ 0.0)
        (smin, smax)
        (fun _ (smin, _) ->
           invalid_arg
             (Printf.sprintf
                "Sofo.Optim.coordinates: `Relative_from_bottom needs a full-rank sketch, \
                 but the smallest singular value of the sketched GGN is %g; damp \
                 absolutely or from the top instead"
                (item [] smin)));
      Infix.(smin *$ factor)
  in
  (* The undamped solve is only defined on a full-rank spectrum, and the
     relative modes tie the damping to a scale the spectrum may not have: a
     sketch with no curvature scales `Relative_from_top's damping to zero with
     it, so `s + gamma` has a zero on the diagonal and the solve would answer
     infinity (or NaN, where `c` is zero too). Naming the case beats handing
     the caller a NaN parameter tree. *)
  Nx.check
    Nx.Ptree.(triple tensor tensor tensor)
    Infix.(smin + gamma >$ 0.0)
    (smin, smax, gamma)
    (fun _ (smin, smax, gamma) ->
       let smin = item [] smin
       and smax = item [] smax
       and gamma = item [] gamma in
       invalid_arg
         (match damping with
          | `Relative_from_top _ when smax = 0.0 ->
            "Sofo.Optim.coordinates: the sketched GGN is zero, so `Relative_from_top \
             scales its damping to zero with it and the solve has no finite answer; no \
             curvature was marked (a loss jitted outside a sketch keeps no marks), or \
             the marked predictions do not depend on the parameters — damp with \
             `Absolute"
          | `Absolute value when value <= 0.0 ->
            Printf.sprintf
              "Sofo.Optim.coordinates: the damped sketched GGN is singular: its smallest \
               singular value is %g and the damping is %g; the undamped inverse needs a \
               full-rank sketch, so damp with a positive `Absolute value or from the top"
              smin
              value
          | _ ->
            Printf.sprintf
              "Sofo.Optim.coordinates: the damped sketched GGN is singular: its smallest \
               singular value is %g and the damping is %g; the solve has no finite \
               answer"
              smin
              gamma));
  let rhs = Infix.(vt *@ reshape [| k; 1 |] c) in
  (* [s] is a row and [rhs] a column: shape the spectrum as a column, or the
     elementwise solve broadcasts [k] against [k; 1] into a [k; k] matrix. *)
  let s = reshape [| k; 1 |] s in
  let damped = Infix.(s + gamma) in
  let rhs =
    match preconditioner with
    | `Inverse -> Infix.(rhs / damped)
    | `Inverse_sqrt -> Infix.(rhs / sqrt damped)
    | `Pseudoinverse -> Infix.(rhs * sqrt s / damped)
  in
  let z = reshape [| k |] Infix.(u *@ rhs) in
  (* Back to the sketch's own coordinates, where [apply] contracts them: the
     step is Θ (Q z). *)
  match q with
  | None -> z
  | Some q -> Infix.(transpose q *@ z)

let update_sketch
      (type p d)
      (structure : (p, d) Nx.Ptree.t)
      ?(lr = 1.0)
      ?damping
      ?preconditioner
      (sk : (p, d) Sketch.t)
      (params : p)
  : p
  =
  let g = gram structure ~k:sk.k sk.dirs in
  let z = coordinates ?damping ?preconditioner ~gram:g sk.ggn sk.c in
  shift structure ~lr:(scalar_like z lr) params (sk.apply z)

(* ── the eager step ──────────────────────────────────────────────────────── *)

let step
      (type p c e d)
      (structure : (p, d) Nx.Ptree.t)
      ~k
      ~lr
      ?damping
      ?preconditioner
      ?custom
      (st : state)
      ~(loss : p -> (c, e, d) Nx.t)
      ~(params : p)
  : p * state * (p, d) Sketch.t
  =
  let at = Sketch.beside_first ~fn:"Sofo.Optim.step" structure params in
  (* Whole on every device of the set, as [sketch_jit] places it: a leaf on
     another device than the first reads it there. *)
  let key = Nx.Rng.place (Nx.Placement.on (Nx.Placement.devices at)) st.key in
  let thetas = directions structure ~key ~k ?custom params in
  let sk = Sketch.run structure loss params thetas in
  let params = update_sketch structure ~lr ?damping ?preconditioner sk params in
  params, next st, sk

(* ── the compiled half ─────────────────────────────────── *)

type ('p, 'd) step_info =
  { loss : 'd Nx.float64_t
  ; c : 'd Nx.float64_t
  ; ggn : 'd Nx.float64_t
  ; gram : 'd Nx.float64_t
  ; q : 'd Nx.float64_t
  ; dirs : 'p
  }

(* [place_all s p x] is [x] with each array at [p], a placement of its own set. *)
let place_all (type s d) (structure : (s, d) Nx.Ptree.t) (p : d Nx.Placement.t) (x : s) =
  Nx.Ptree.map structure (fun _ a -> place p a) x

let sketch_jit
      ?beam
      ?parallel
      ~k
      (placement : 'd Nx.Placement.t)
      (p : ('p, 'd) Nx.Ptree.t)
      (a : ('aux, 'd) Nx.Ptree.t)
      loss
  =
  let module Out = struct
    type 'd t =
      { loss : 'd Nx.float64_t
      ; c : 'd Nx.float64_t
      ; ggn : 'd Nx.float64_t
      ; gram : 'd Nx.float64_t
      ; q : 'd Nx.float64_t
      }
    [@@deriving ptree]
  end
  in
  let sketch key aux (custom : 'p option) params =
    let dirs = directions p ~key ?custom ~k params in
    let k = Sketch.k_of p dirs in
    let sk = Sketch.run p (fun params -> loss params aux) params dirs in
    let gram = gram p ~k dirs in
    Out.{ loss = sk.loss; c = sk.c; ggn = sk.ggn; gram; q = inverse_sqrt_ns gram }, dirs
  in
  let f =
    Rune.jit
      ?beam
      ?parallel
      Nx.Ptree.(Nx.Rng.ptree @-> a @-> option p @-> p @-> returns (pair (v Out.walk) p))
      sketch
  in
  fun ~key ~aux ?custom params ->
    let key = Nx.Rng.place (Nx.Placement.uncut placement) key in
    let custom = Option.map (place_all p placement) custom in
    let aux = place_all a placement aux in
    let params = place_all p placement params in
    let out, dirs = f key aux custom params in
    { loss = out.loss; c = out.c; ggn = out.ggn; gram = out.gram; q = out.q; dirs }

(* [params - lr * Θ z], compiled, so it runs where the parameters and the
   directions live. [z] and [lr] are inputs of the program, not constants of
   it, so a new coordinate vector and a new learning rate cost a replay rather
   than a retrace.

   [Rune.jit] keeps its program per closure, not per program text: each call
   builds a fresh [Jit.create] and that is what holds the compiled program. A
   shift built inside [update] would therefore recompile — and, under [beam],
   re-run its kernel search — on every training iteration. Build it once per
   structure, outside the loop: [update_jit] does. *)
let shift_jit (type p d) ?beam ?parallel (p : (p, d) Nx.Ptree.t)
  : p -> p -> d Nx.float64_t -> d Nx.float64_t -> p
  =
  Rune.jit
    ?beam
    ?parallel
    Nx.Ptree.(p @-> p @-> tensor @-> tensor @-> returns p)
    (fun params dirs (z : d Nx.float64_t) lr ->
       shift p ~lr params (apply p ~k:(shape z).(0) dirs z))

(* [update_jit ?beam ?parallel placement p] is {!update} with the compiled
   shift hoisted out of the call. Build it once and every iteration replays
   the program: [Rune.jit] caches per closure, so a per-call build would
   compile the step again each time.

   The step, and the state that produced it, advance together: the caller
   threads one state through the loop, so the key the sketch consumed and the
   key the next sketch is drawn from cannot drift apart.

   The solve runs where the sketch ran when that set computes eagerly
   ({!Nx.Devices.has_kernels}) — the eager SVD of the backend, never the
   Jacobi program [Rune.jit] would build — and on the host when it does not,
   since a set minted without kernels computes only under the compiler. Either
   way [k] coordinates come back to [placement] for the compiled shift: a
   view where they were solved, a copy of [k] numbers where they were not. *)
let update_jit
      (type p d)
      ?beam
      ?parallel
      (placement : d Nx.Placement.t)
      (p : (p, d) Nx.Ptree.t)
  =
  let shift = shift_jit ?beam ?parallel p in
  let eager = Nx.Devices.has_kernels (Nx.Placement.devices placement) in
  let solve
        (type e)
        ?damping
        ?preconditioner
        ~(at : e Nx.Placement.t)
        (o : (p, d) step_info)
    =
    let z =
      coordinates
        ?damping
        ?preconditioner
        ~q:(place at o.q)
        (place at o.ggn)
        (place at o.c)
    in
    place placement z
  in
  fun ?(lr = 1.0)
    ?damping
    ?preconditioner
    (st : state)
    (params : p)
    (o : (p, d) step_info) ->
    let z =
      if eager
      then solve ?damping ?preconditioner ~at:placement o
      else solve ?damping ?preconditioner ~at:Nx.Host.on o
    in
    ( shift
        (place_all p placement params)
        (place_all p placement o.dirs)
        z
        (scalar_at placement float64 lr)
    , next st )

let update ?beam ?parallel ?lr ?damping ?preconditioner placement p st params o =
  let step = update_jit ?beam ?parallel placement p in
  step ?lr ?damping ?preconditioner st params o
