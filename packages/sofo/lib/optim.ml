(*---------------------------------------------------------------------------
  Copyright (c) 2026 The SOFO authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The SOFO update (Algorithm 1, lines 10–12), vega-flavoured: pure functions
   over parameter structures, a state that is nothing but the direction stream
   and an iteration counter, and hyperparameters passed per step.

   Two halves, and the split is forced by the hardware rather than chosen:

   - the *sketching* half is differentiable and compiles, so [sketch_jit]
     wraps the (key, aux, params) → (loss, c, G̃, Θ, gram) computation in
     [Rune.jit];
   - the *update* half whitens the drawn basis with Cholesky ([Q = L⁻¹]) and
     solves the whitened [k×k] GGN by eigendecomposition ([Nx.eigh]). Raven
     lowers both to loops of scalar/Jacobi work under [Rune.jit], while every
     eager backend carries LAPACK/blocked routines — orders of magnitude faster
     at k = 512 — so the k×k solve runs eagerly at O(k³) (on the device when
     the device set has eager kernels, on the host otherwise), and the
     parameter shift compiles where the parameters live.

   Everything here is a pure function of values. The only state is [state]: the
   key the directions are drawn from, carried as an int32 tensor so it can ride
   a compiled step as an ordinary input leaf, and the iteration counter, which
   stays on the host because it only ever feeds key derivation and schedules.
   An iteration consumes that state and produces its successor, so [step] and
   [step_jit] return the two together and a loop threads one state rather than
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

(* [gram structure ~k dirs] is ΘᵀΘ: the [k×k] Gram matrix of the tangents,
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
   [Nx.svd] would, [z = u diag(±s) uᵀ], at about half the cost on host and 10×
   faster on GPU. Taking magnitudes keeps the SVD's semantics where rounding
   leaves an eigenvalue of a positive semi-definite matrix slightly negative.

   The extrema are 0-d tensors, not host floats: the solve runs where the
   matrix lies, and the only readers of [s_max] and [s_min] are the damping and
   the guards, which [Nx.check] answers where the matrix lies too — nothing
   here pulls a value across to build a message most steps never raise. *)
let spectrum (z : 'd Nx.float64_t) =
  let w, u = eigh float64 z in
  let s = abs w in
  u, s, max s, min s

(* The whitening transform Q = L⁻¹ of a Gram matrix Z = L Lᵀ: Q Z Qᵀ = I, so
   Θ̃ = Θ Qᵀ has orthonormal columns. Any orthonormalizing factor Q differs from
   the symmetric inverse square root Z^{-1/2} only by an orthogonal matrix R
   (Q = R Z^{-1/2}), which cancels in U (S + γI)^{-p} Uᵀ and Qᵀ z_w — so
   whitening by Cholesky produces the same parameter step to rounding, at a
   fraction of the cost (1.6 ms on host and 4.4–5.7 ms on GPU at k = 512,
   versus 22–43 ms for [eigh] and 41 ms for Newton–Schulz under [Rune.jit]).

   A rank-deficient Gram has no positive-definite Cholesky factor (pivots hit
   zero or NaN, or the diagonal collapses relative to its maximum), so it
   raises rather than returning NaNs. *)
let cholesky_whiten (z : 'd Nx.float64_t) : 'd Nx.float64_t =
  let k = (shape z).(0) in
  let l = cholesky z in
  let d = diagonal l in
  let dmin = min d
  and dmax = max d in
  Nx.check
    Nx.Ptree.(pair tensor tensor)
    (all Infix.(d >$ 0.0 && d > dmax *$ 1e-6))
    (dmin, dmax)
    (fun _ (dmin, dmax) ->
       let dmin = item [] dmin
       and dmax = item [] dmax in
       invalid_arg
         (Printf.sprintf
            "Sofo.Optim: the drawn directions cannot be whitened — their Gram matrix is \
             rank-deficient (diag ratio = %.2g), so %d orthonormal directions do not fit \
             in what they span; whitening needs at least as many parameters that can \
             carry a direction as there are lanes."
            (if Float.is_finite dmin && Float.is_finite dmax && dmax > 0.0
             then dmin /. dmax
             else 0.0)
            k));
  solve_triangular l (eye_at (beside z) float64 k)

(* ── the update (Alg. 1, lines 10–12) ────────────────────────────────────── *)

(* z = U (S + γ I)^{-p} Uᵀ C, from the spectrum of the sketched GGN, with γ set
   by the damping mode and p by the preconditioner (1, Alg. 1's; or 1/2, which
   caps what a poorly resolved direction can contribute). G̃ is symmetric
   positive semi-definite, so Algorithm 1's SVD is its eigendecomposition
   ([spectrum]).

   [gram] whitens before it solves: G̃ ← Q G̃ Qᵀ and C ← Q C with Q = L⁻¹
   (ΘᵀΘ = L Lᵀ), and the coordinates come back through Qᵀ so that [apply] of
   them is the step. *)
let coordinates
      ?(damping : damping = `Relative_from_top 1e-6)
      ?(preconditioner : preconditioner = `Inverse)
      ?gram
      (ggn : 'd Nx.float64_t)
      (c : 'd Nx.float64_t)
  : 'd Nx.float64_t
  =
  let k = (shape c).(0) in
  let q = Option.map cholesky_whiten gram in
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
     step is Θ (Qᵀ z). *)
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
  let key = Nx.Rng.place at st.key in
  let thetas = directions structure ~key ~k ?custom params in
  let sk = Sketch.run structure loss params thetas in
  let params = update_sketch structure ~lr ?damping ?preconditioner sk params in
  params, next st, sk

(* ── the compiled loop ───────────────────────────────────────────────────── *)

type ('p, 'd) step_info =
  { loss : 'd Nx.float64_t
  ; c : 'd Nx.float64_t
  ; ggn : 'd Nx.float64_t
  ; gram : 'd Nx.float64_t
  ; dirs : 'p
  }

let sketch_jit
      ?beam
      ?parallel
      ~k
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
      }
    [@@deriving ptree]
  end
  in
  let sketch key aux (custom : 'p option) params =
    let dirs = directions p ~key ?custom ~k params in
    let k = Sketch.k_of p dirs in
    let sk = Sketch.run p (fun params -> loss params aux) params dirs in
    let gram = gram p ~k dirs in
    Out.{ loss = sk.loss; c = sk.c; ggn = sk.ggn; gram }, dirs
  in
  let f =
    Rune.jit
      ?beam
      ?parallel
      Nx.Ptree.(Nx.Rng.ptree @-> a @-> option p @-> p @-> returns (pair (v Out.walk) p))
      sketch
  in
  fun ~key ~aux ?custom params ->
    let at = Sketch.beside_first ~fn:"Sofo.Optim.sketch_jit" p params in
    let key = Nx.Rng.place at key in
    let out, dirs = f key aux custom params in
    { loss = out.loss; c = out.c; ggn = out.ggn; gram = out.gram; dirs }

(* [params - lr * Θ z], compiled, so it runs where the parameters and the
   directions live. [z] and [lr] are inputs of the program, not constants of
   it, so a new coordinate vector and a new learning rate cost a replay rather
   than a retrace. *)
let shift_jit (type p d) ?beam ?parallel (p : (p, d) Nx.Ptree.t)
  : p -> p -> d Nx.float64_t -> d Nx.float64_t -> p
  =
  Rune.jit
    ?beam
    ?parallel
    Nx.Ptree.(p @-> p @-> tensor @-> tensor @-> returns p)
    (fun params dirs (z : d Nx.float64_t) lr ->
       shift p ~lr params (apply p ~k:(shape z).(0) dirs z))

let update_jit (type p d) ?beam ?parallel (p : (p, d) Nx.Ptree.t) =
  let shift = shift_jit ?beam ?parallel p in
  let solve_host ?damping ?preconditioner (o : (p, d) step_info) =
    coordinates
      ?damping
      ?preconditioner
      ~gram:(place Nx.Host.on o.gram)
      (place Nx.Host.on o.ggn)
      (place Nx.Host.on o.c)
  in
  fun ?(lr = 1.0)
    ?damping
    ?preconditioner
    (st : state)
    (params : p)
    (o : (p, d) step_info) ->
    let at = Sketch.beside_first ~fn:"Sofo.Optim.update_jit" p params in
    let z =
      if Nx.Devices.has_kernels (Nx.Placement.devices at)
      then coordinates ?damping ?preconditioner ~gram:o.gram o.ggn o.c
      else place at (solve_host ?damping ?preconditioner o)
    in
    shift params o.dirs z (scalar_at at float64 lr), next st

let step_jit ?beam ?parallel ~k p a loss =
  let sketch_step = sketch_jit ?beam ?parallel ~k p a loss in
  let update_step = update_jit ?beam ?parallel p in
  fun ?(lr = 1.0) ?damping ?preconditioner ?custom ~aux (st : state) params ->
    let out = sketch_step ~key:st.key ~aux ?custom params in
    let params', st' = update_step ~lr ?damping ?preconditioner st params out in
    let k = (shape out.c).(0) in
    let sk : (_, _) Sketch.t =
      { k
      ; loss = out.loss
      ; c = out.c
      ; ggn = out.ggn
      ; dirs = out.dirs
      ; apply =
          (fun z ->
            if Nx.shape z <> [| k |]
            then
              invalid_arg
                (Format.asprintf
                   "Sofo.sketch: apply takes a k-vector (shape [%d]), got shape %a"
                   k
                   pp_shape
                   (Nx.shape z));
            apply p ~k out.dirs z)
      }
    in
    params', st', sk
