(*---------------------------------------------------------------------------
  Copyright (c) 2026 The SOFO authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The optimizer: the subspace Newton solve, the step, the state, and the
   compiled half.

   The checks are mostly reference-free, because the arithmetic is: on a loss
   that is exactly quadratic (a linear model under a mean-squared error), the
   sketch's second-order model is exact, so a step with no damping and unit
   learning rate must *annihilate* the sketched gradient C at the new
   parameters. That single property exercises the SVD solve, the damping, the
   lane contraction and the parameter shift together — and a hand-written
   solver is the reference for the cases where a property is not enough.

   The other half is administrative and matters as much: leaves that cannot
   carry a direction are passed through untouched, each leaf keeps its dtype,
   the state's key stream is reproducible, and a compiled step agrees with the
   eager one it is supposed to replace. *)

open Nx
open Windtrap

let f64 = float64
let f32 = float32

let check_arr ?(eps = 1e-9) ?(rel = 0.0) ~msg expected actual =
  let actual = to_array actual in
  equal ~msg int (Array.length expected) (Array.length actual);
  Array.iteri
    (fun i e ->
       equal
         ~msg:(Printf.sprintf "%s[%d]" msg i)
         (float (eps +. (rel *. Float.abs e)))
         e
         actual.(i))
    expected

let max_abs t = item [] (max (abs t))

(* Keys are private tensors; this is how a test reads one. *)
let key0 (key : Nx.host Nx.Rng.key) = item [ 0 ] (key :> Nx.host Nx.int32_t)

(* ── fixtures ────────────────────────────────────────────────────────────── *)

(* A parameter structure with a float64 leaf, a float32 one, and an int leaf
   that no direction may move. *)
type 'd params =
  { w : 'd Nx.float64_t (* [d;o] *)
  ; v : 'd Nx.float32_t (* [d;1] *)
  ; tag : 'd Nx.int32_t (* [2] *)
  }
[@@deriving ptree]

let params_ptree : (Nx.host params, Nx.host) Nx.Ptree.t = Nx.Ptree.v walk_params

(* [Optim] takes a value structure — its type and its tree — not a walk
   module, so the parameter record is wrapped once at [params_ptree]; nothing
   else is needed. *)

let d = 4
let o = 3
let n = 32
let k = 3
let key = Nx.Rng.key 7
let x = Nx.Rng.normal ~key:(Nx.Rng.key 1) f64 [| n; d |]
let xv = cast f32 x

(* Student-teacher data: the targets are reachable exactly, so the loss can
   actually be driven to zero and "the step decreases the loss" is a statement
   about the optimizer rather than about the noise floor of random labels. *)
let w_teacher = Infix.(Nx.Rng.normal ~key:(Nx.Rng.key 2) f64 [| d; o |] *$ 0.5)
let targets = Infix.(x *@ w_teacher)
let v_teacher = Infix.(Nx.Rng.normal ~key:(Nx.Rng.key 3) f32 [| d; 1 |] *$ 0.5)
let yv = Infix.(xv *@ v_teacher)

let params () =
  { w = Infix.(Nx.Rng.normal ~key:(Nx.Rng.key 4) f64 [| d; o |] *$ 0.1)
  ; v = Infix.(Nx.Rng.normal ~key:(Nx.Rng.key 5) f32 [| d; 1 |] *$ 0.1)
  ; tag = create Nx.int32 [| 2 |] [| 3l; 5l |]
  }

(* Two little losses, one per float leaf, the second evaluated in float32 —
   exactly quadratic overall, so the sketch's model is exact. *)
let loss p =
  let l1 = Sofo.mse ~target:targets Infix.(x *@ p.w) in
  let l2 = Sofo.mse ~target:yv Infix.(xv *@ p.v) in
  Infix.(l1 + cast f64 l2)

(* Two parameter-shaped tangents, for the custom set the tests complete with
   random lanes. The int leaf is inert, as it is in a direction draw. *)
let custom_tangents () =
  [ { w = full f64 [| d; o |] 1.0
    ; v = full f32 [| d; 1 |] 2.0
    ; tag = zeros Nx.int32 [| 2 |]
    }
  ; { w = full f64 [| d; o |] (-0.5)
    ; v = full f32 [| d; 1 |] 0.25
    ; tag = zeros Nx.int32 [| 2 |]
    }
  ]

(* Θ is a pure function of the key, so a fixed key makes every reference below
   use the same subspace as the sketch it checks. *)
let thetas_of p = Sofo.Optim.directions params_ptree ~key ~k p
let sampler k p = Sofo.Optim.directions params_ptree ~key ~k p
let sketch_at p = Sofo.sketch params_ptree loss p (thetas_of p)

(* The same model without the float32 leaf, for the statements that should sit
   at float64 rounding rather than at the float32 branch's. *)
let loss64 p = Sofo.mse ~target:targets Infix.(x *@ p.w)
let sketch64 p = Sofo.sketch params_ptree loss64 p (thetas_of p)

(* ── directions ──────────────────────────────────────────────────────────── *)

let test_directions_shapes_and_non_float_leaves () =
  let p = params () in
  let thetas = thetas_of p in
  equal ~msg:"w lanes" int k (Nx.shape thetas.w).(0);
  equal ~msg:"w lane width" int d (Nx.shape thetas.w).(1);
  equal ~msg:"w lane height" int o (Nx.shape thetas.w).(2);
  equal ~msg:"v lanes" int k (Nx.shape thetas.v).(0);
  equal ~msg:"v keeps its dtype" string "float32" (Nx.Dtype.name (Nx.dtype thetas.v));
  equal ~msg:"w keeps its dtype" string "float64" (Nx.Dtype.name (Nx.dtype thetas.w));
  equal ~msg:"the tag gets lanes too" int k (Nx.shape thetas.tag).(0);
  check_arr
    ~msg:"a leaf that cannot carry a direction gets zeros"
    [| 0.0; 0.0; 0.0; 0.0; 0.0; 0.0 |]
    (cast f64 thetas.tag)

let test_directions_are_pure_in_the_key () =
  let p = params () in
  let a = thetas_of p in
  let b = thetas_of p in
  check_arr ~msg:"same key, same Θ" (to_array a.w) b.w;
  let other = Sofo.Optim.directions params_ptree ~key:(Nx.Rng.fold_in key 1) ~k p in
  let same = max_abs Infix.(a.w - other.w) = 0.0 in
  is_false ~msg:"a different key gives a different subspace" same;
  (* an explicit key is not affected by the ambient scope *)
  let scoped =
    Nx.Rng.with_key (Nx.Rng.key 99) (fun () ->
      Sofo.Optim.directions params_ptree ~key ~k p)
  in
  check_arr ~msg:"~key pins the draw" (to_array a.w) scoped.w

let test_apply_picks_lanes () =
  let p = params () in
  let thetas = thetas_of p in
  let b = params () in
  List.iter
    (fun i ->
       let z = create f64 [| k |] (Array.init k (fun j -> if i = j then 1.0 else 0.0)) in
       let step = Sofo.Optim.apply params_ptree ~k thetas z in
       check_arr ~msg:"apply e_i is lane i" (to_array (slice [ Nx.I i ] thetas.w)) step.w;
       equal
         ~msg:"the tag leaf gets the zero direction"
         (array int32)
         [| 0l; 0l |]
         (to_array step.tag);
       equal
         ~msg:"... and the model's tag is not read"
         (array int32)
         (to_array b.tag)
         [| 3l; 5l |])
    (List.init k Fun.id)

let test_apply_agrees_with_the_sketch () =
  (* The record's [apply] is the same map as [Sofo.Optim.apply]: one reads the
     directions from the driver, the other takes them as a value, which is what
     a compiled step can hand back. *)
  let p = params () in
  let sk = sketch_at p in
  let z = create f64 [| k |] [| 0.7; -1.3; 0.4 |] in
  let a = sk.apply z
  and b = Sofo.Optim.apply params_ptree ~k (thetas_of p) z in
  check_arr ~msg:"same direction" (to_array a.w) b.w;
  check_arr ~msg:"same float32 direction" (to_array a.v) b.v

let test_tangents_stack_a_list () =
  (* [tangents] puts the list on the lane axis: lane [i] is the [i]th tangent,
     not a coordinate of one. *)
  let ts = custom_tangents () in
  let custom = Sofo.Optim.tangents params_ptree ts in
  equal ~msg:"one lane per tangent" int 2 (Nx.shape custom.w).(0);
  equal ~msg:"the int leaf gets lanes too" int 2 (Nx.shape custom.tag).(0);
  List.iteri
    (fun i t ->
       check_arr
         ~msg:(Printf.sprintf "lane %d of w" i)
         (to_array t.w)
         (slice [ Nx.I i ] custom.w);
       check_arr
         ~msg:(Printf.sprintf "lane %d of v" i)
         (to_array t.v)
         (slice [ Nx.I i ] custom.v))
    ts

let test_directions_completes_custom () =
  (* The custom lanes are the prefix of the draw, and the random completion is
     the same draw an all-random sketch of [k - m] lanes would make. *)
  let p = params () in
  let custom = Sofo.Optim.tangents params_ptree (custom_tangents ()) in
  let k = 5 in
  let m = 2 in
  let dirs = Sofo.Optim.directions params_ptree ~key ~custom ~k p in
  let random = Sofo.Optim.directions params_ptree ~key ~k:(k - m) p in
  equal ~msg:"the total lane count" int k (Nx.shape dirs.w).(0);
  equal ~msg:"the int leaf gets k lanes" int k (Nx.shape dirs.tag).(0);
  check_arr
    ~msg:"the int leaf stays zero"
    [| 0.0; 0.0; 0.0; 0.0; 0.0; 0.0; 0.0; 0.0; 0.0; 0.0 |]
    (cast f64 dirs.tag);
  for i = 0 to m - 1 do
    check_arr
      ~msg:(Printf.sprintf "custom w lane %d" i)
      (to_array (slice [ Nx.I i ] custom.w))
      (slice [ Nx.I i ] dirs.w);
    check_arr
      ~msg:(Printf.sprintf "custom v lane %d" i)
      (to_array (slice [ Nx.I i ] custom.v))
      (slice [ Nx.I i ] dirs.v)
  done;
  for i = 0 to k - m - 1 do
    check_arr
      ~msg:(Printf.sprintf "random w lane %d" i)
      (to_array (slice [ Nx.I i ] random.w))
      (slice [ Nx.I (m + i) ] dirs.w);
    check_arr
      ~msg:(Printf.sprintf "random v lane %d" i)
      (to_array (slice [ Nx.I i ] random.v))
      (slice [ Nx.I (m + i) ] dirs.v)
  done

let test_directions_custom_fills_k () =
  let p = params () in
  let custom = Sofo.Optim.tangents params_ptree (custom_tangents ()) in
  let dirs = Sofo.Optim.directions params_ptree ~key ~custom ~k:2 p in
  check_arr ~msg:"all custom w" (to_array custom.w) dirs.w;
  check_arr ~msg:"all custom v" (to_array custom.v) dirs.v;
  is_true ~msg:"the int leaf is still zero" (max_abs (cast f64 dirs.tag) = 0.0)

let test_directions_reject_bad_custom () =
  let p = params () in
  let custom = Sofo.Optim.tangents params_ptree (custom_tangents ()) in
  raises_match Exn.invalid_arg (fun () ->
    ignore (Sofo.Optim.directions params_ptree ~key ~custom ~k:1 p));
  let mismatched =
    { w = ones f64 [| 2; d; o |]
    ; v = ones f32 [| 1; d; 1 |]
    ; tag = zeros Nx.int32 [| 2; 2 |]
    }
  in
  raises_match Exn.invalid_arg (fun () ->
    ignore (Sofo.Optim.directions params_ptree ~key ~custom:mismatched ~k:4 p))

let test_a_caller_draw_is_never_a_lane () =
  (* The state key is the direction stream's root and a caller derives keys of
     its own from it — the examples' minibatch key is [fold_in state.key c].
     None of those draws may be a lane the sketch already spent, or the
     "random" subspace would be a function of the data it measures. *)
  let p = params () in
  let dirs = thetas_of p in
  let lanes = List.init k (fun i -> to_array (slice [ Nx.I i ] dirs.w)) in
  List.iter
    (fun c ->
       let drawn = to_array (Nx.Rng.normal ~key:(Nx.Rng.fold_in key c) f64 [| d * o |]) in
       List.iteri
         (fun i lane ->
            is_false
              ~msg:(Printf.sprintf "fold_in(key, %d) is not lane %d" c i)
              (Array.equal Float.equal lane drawn))
         lanes)
    [ 0; 1; 2; 3 ]

(* ── the solve ───────────────────────────────────────────────────────────── *)

let test_coordinates_identity () =
  let c = create f64 [| k |] [| 1.0; -2.0; 3.5 |] in
  let z = Sofo.Optim.coordinates ~damping:(`Absolute 0.0) (eye f64 k) c in
  check_arr ~msg:"G̃ = I: z = C" (to_array c) z;
  let z = Sofo.Optim.coordinates ~damping:(`Relative_from_top 0.5) (eye f64 k) c in
  check_arr ~msg:"G̃ = I, λ = 0.5: z = C / 1.5" [| 1.0 /. 1.5; -2.0 /. 1.5; 3.5 /. 1.5 |] z

let test_coordinates_diagonal () =
  let s = [| 4.0; 1.0; 0.25 |] in
  let ggn =
    create f64 [| k; k |] [| s.(0); 0.0; 0.0; 0.0; s.(1); 0.0; 0.0; 0.0; s.(2) |]
  in
  let c = create f64 [| k |] [| 1.0; -2.0; 3.0 |] in
  let z = Sofo.Optim.coordinates ~damping:(`Absolute 0.0) ggn c in
  check_arr ~msg:"z = C / s" [| 0.25; -2.0; 12.0 |] z;
  let z = Sofo.Optim.coordinates ~damping:(`Relative_from_top 0.5) ggn c in
  check_arr ~msg:"z = C / (s + λ·s_max)" [| 1.0 /. 6.0; -2.0 /. 3.0; 3.0 /. 2.25 |] z;
  (* the three modes on the same diagonal G̃: s = [4; 1; 0.25], c = [1; -2; 3] *)
  let z = Sofo.Optim.coordinates ~damping:(`Absolute 0.5) ggn c in
  check_arr
    ~msg:"absolute: z = C / (s + 0.5)"
    [| 1.0 /. 4.5; -2.0 /. 1.5; 3.0 /. 0.75 |]
    z;
  let z = Sofo.Optim.coordinates ~damping:(`Relative_from_bottom 0.5) ggn c in
  check_arr
    ~msg:"relative from the bottom: z = C / (s + 0.5·s_min)"
    [| 1.0 /. 4.125; -2.0 /. 1.125; 3.0 /. 0.375 |]
    z;
  (* the square-root preconditioner on the same G̃ and γ = 2:
     z = C / sqrt(s + 2) *)
  let z =
    Sofo.Optim.coordinates
      ~damping:(`Relative_from_top 0.5)
      ~preconditioner:`Inverse_sqrt
      ggn
      c
  in
  check_arr
    ~msg:"inverse sqrt: z = C / sqrt(s + γ)"
    [| 1.0 /. Float.sqrt 6.0; -2.0 /. Float.sqrt 3.0; 2.0 |]
    z;
  (* and the defaults are Algorithm 1's: relative to the top, inverted *)
  let d = Sofo.Optim.coordinates ggn c in
  let t = Sofo.Optim.coordinates ~damping:(`Relative_from_top 1e-6) ggn c in
  check_arr ~msg:"the default is `Relative_from_top 1e-6" (to_array d) t;
  let i = Sofo.Optim.coordinates ~preconditioner:`Inverse ggn c in
  check_arr ~msg:"the default preconditioner is `Inverse" (to_array d) i

let test_coordinates_survives_a_singular_direction () =
  (* A rank-deficient sketch (a lane the data does not excite) is exactly what
     the relative damping is for: without it the direction has no meaning, with
     it the coordinate is finite and small. *)
  let ggn = create f64 [| k; k |] [| 2.0; 0.0; 0.0; 0.0; 0.0; 0.0; 0.0; 0.0; 0.0 |] in
  let c = create f64 [| k |] [| 1.0; 1.0; 1.0 |] in
  (* The solve of a singular system is only defined through the damping: the
     null direction is resolved with magnitude |c|/(λ·s_max), finite but large
     when λ is small, and suppressed as λ grows. *)
  let z = Sofo.Optim.coordinates ~damping:(`Relative_from_top 1e-3) ggn c in
  is_true ~msg:"finite" (Array.for_all Float.is_finite (to_array z));
  check_arr
    ~msg:"the damped diagonal formula"
    [| 1.0 /. 2.002; 1.0 /. 0.002; 1.0 /. 0.002 |]
    z;
  let z = Sofo.Optim.coordinates ~damping:(`Relative_from_top 1.0) ggn c in
  is_true ~msg:"more damping shrinks the null direction" (Float.abs (item [ 1 ] z) < 1.0);
  check_arr ~msg:"λ = 1: z = C / (s + 2)" [| 1.0 /. 4.0; 0.5; 0.5 |] z;
  (* the modes that do not need a full-rank sketch still work: absolute damping
     is its own reference, and damping from the top has s_max to lean on *)
  let z = Sofo.Optim.coordinates ~damping:(`Absolute 0.5) ggn c in
  check_arr ~msg:"absolute on a singular sketch" [| 1.0 /. 2.5; 2.0; 2.0 |] z;
  let z = Sofo.Optim.coordinates ~damping:(`Relative_from_top 0.5) ggn c in
  check_arr ~msg:"from the top on a singular sketch" [| 1.0 /. 3.0; 1.0; 1.0 |] z;
  (* and the one that does says so *)
  raises_match Exn.invalid_arg (fun () ->
    ignore (Sofo.Optim.coordinates ~damping:(`Relative_from_bottom 0.5) ggn c));
  (* an undamped inverse needs the rank the singular sketch lacks *)
  raises_match Exn.invalid_arg (fun () ->
    ignore (Sofo.Optim.coordinates ~damping:(`Absolute 0.0) ggn c))

let test_coordinates_compiles () =
  (* The solve is eager, and it is the same function under [Rune.jit]: the
     spectrum's extrema are tensors and its refusals [Nx.check]s, so nothing in
     it needs the host. That is what keeps one implementation of the solve
     rather than a host one and a slightly different traced one. *)
  let solve =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (fun ggn c -> Sofo.Optim.coordinates ~damping:(`Absolute 0.5) ggn c)
  in
  let s = [| 4.0; 1.0; 0.25 |] in
  let ggn =
    create f64 [| k; k |] [| s.(0); 0.0; 0.0; 0.0; s.(1); 0.0; 0.0; 0.0; s.(2) |]
  in
  let c = create f64 [| k |] [| 1.0; -2.0; 3.0 |] in
  check_arr
    ~eps:1e-12
    ~msg:"the traced solve is the eager one"
    (to_array (Sofo.Optim.coordinates ~damping:(`Absolute 0.5) ggn c))
    (solve ggn c)

let test_coordinates_rejects_a_spectrum_it_cannot_invert () =
  (* A sketch with no curvature at all — a loss whose little losses were never
     marked, say — leaves `Relative_from_top nothing to scale its damping by,
     so the damped diagonal is zero and the solve has no finite answer. It
     raises instead of returning NaNs; absolute damping has a scale of its own
     and still solves. *)
  let ggn = zeros f64 [| k; k |] in
  let c = create f64 [| k |] [| 1.0; -2.0; 0.5 |] in
  raises_match Exn.invalid_arg (fun () -> ignore (Sofo.Optim.coordinates ggn c));
  raises_match Exn.invalid_arg (fun () ->
    ignore (Sofo.Optim.coordinates ~preconditioner:`Inverse_sqrt ggn c));
  check_arr
    ~msg:"absolute damping solves a zero GGN"
    [| 1000.0; -2000.0; 500.0 |]
    (Sofo.Optim.coordinates ~damping:(`Absolute 1e-3) ggn c);
  check_arr
    ~msg:"a zero gradient under absolute damping is a zero step"
    [| 0.0; 0.0; 0.0 |]
    (Sofo.Optim.coordinates ~damping:(`Absolute 1e-3) ggn (zeros f64 [| k |]))

(* ── the update ──────────────────────────────────────────────────────────── *)

let test_update_annihilates_the_sketched_gradient () =
  (* The strongest statement available without a reference: the loss is exactly
     quadratic, so with no damping and unit learning rate the step solves the
     sketched subspace problem exactly and the gradient's projection C must
     vanish at the new parameters. *)
  let p = params () in
  let sk = sketch64 p in
  let p' = Sofo.Optim.update_sketch params_ptree ~lr:1.0 ~damping:(`Absolute 0.0) sk p in
  let sk' = sketch64 p' in
  is_true
    ~msg:(Printf.sprintf "|C'| = %.3g at the new parameters" (max_abs sk'.c))
    (max_abs sk'.c < 1e-9);
  is_true ~msg:"the loss decreased" (item [] sk'.loss < item [] sk.loss)

let test_update_respects_the_learning_rate () =
  let p = params () in
  let sk = sketch_at p in
  let p0 = Sofo.Optim.update_sketch params_ptree ~lr:0.0 sk p in
  check_arr ~msg:"lr = 0 moves nothing" (to_array p.w) p0.w;
  check_arr ~msg:"lr = 0 moves nothing (float32)" (to_array p.v) p0.v;
  let p1 = Sofo.Optim.update_sketch params_ptree ~lr:1.0 sk p in
  is_true ~msg:"lr = 1 moves something" (max_abs Infix.(p1.w - p.w) > 0.0)

let test_update_leaves_dtypes_and_non_float_leaves_alone () =
  let p = params () in
  let sk = sketch_at p in
  let p' = Sofo.Optim.update_sketch params_ptree ~lr:1.0 sk p in
  equal ~msg:"float64 stays float64" string "float64" (Nx.Dtype.name (Nx.dtype p'.w));
  equal ~msg:"float32 stays float32" string "float32" (Nx.Dtype.name (Nx.dtype p'.v));
  equal
    ~msg:"a leaf that cannot carry a direction is untouched"
    string
    (to_string p.tag)
    (to_string p'.tag)

let test_update_uses_damping () =
  (* Damping shrinks the step: with λ comparable to the curvature the move is
     smaller than the undamped solve's, and the loss still decreases. *)
  let p = params () in
  let sk = sketch_at p in
  let undamped =
    Sofo.Optim.update_sketch params_ptree ~lr:1.0 ~damping:(`Absolute 0.0) sk p
  in
  let damped =
    Sofo.Optim.update_sketch params_ptree ~lr:1.0 ~damping:(`Relative_from_top 1.0) sk p
  in
  is_true
    ~msg:"damped step is shorter"
    (max_abs Infix.(damped.w - p.w) < max_abs Infix.(undamped.w - p.w));
  is_true ~msg:"damped step still decreases the loss" (item [] sk.loss > 0.0)

(* ── whitening the sampled basis ─────────────────────────────────────────── *)

let test_gram_of_constant_directions () =
  (* ΘΘᵀ is a leafwise reduction: every float leaf contributes its own outer
     product, its dtype does not matter, and a leaf that cannot carry a
     direction contributes nothing. With every lane the same, each entry is the
     number of parameters that carry a direction. *)
  let k = 3 in
  let dirs =
    { w = ones f64 [| k; d; o |]
    ; v = ones f32 [| k; d; 1 |]
    ; tag = zeros Nx.int32 [| k; 2 |]
    }
  in
  let z = Sofo.Optim.gram params_ptree ~k dirs in
  check_arr ~msg:"Z = P·J" (Array.make (k * k) (float_of_int ((d * o) + d))) z

(* A per-lane rescaling of a direction tree: the same subspace, in a different
   basis. *)
let stretch
      (type q)
      (structure : (q, Nx.host) Nx.Ptree.t)
      (s : Nx.host Nx.float64_t)
      (t : q)
  : q
  =
  let k = numel s in
  Nx.Ptree.map
    structure
    (fun _ leaf ->
       if Nx.Dtype.is Nx.Dtype.Float (Nx.dtype leaf)
       then (
         let shape =
           Array.append [| k |] (Array.make (Array.length (Nx.shape leaf) - 1) 1)
         in
         cast (Nx.dtype leaf) Infix.(reshape shape s * cast float64 leaf))
       else leaf)
    t

let test_whitening_makes_the_step_independent_of_the_basis () =
  (* A step is a vector of parameter space, so it can depend on the subspace the
     directions span and not on the basis they were drawn in. Whitening is what
     makes that true once damping is in play: the damped solve of the raw GGN is
     a different step for a different draw, because s_max is then a property of
     the draw rather than of the curvature. Here the two draws span exactly the
     same subspace and differ only in their lanes' lengths. *)
  let p = params () in
  let s = create f64 [| k |] [| 1.0; 2.0; 4.0 |] in
  let raw k p = Sofo.Optim.directions params_ptree ~key ~k p in
  let stretched k p = stretch params_ptree s (raw k p) in
  let damping = `Relative_from_top 0.1 in
  let sk_raw = Sofo.sketch params_ptree loss p (raw k p) in
  let sk_str = Sofo.sketch params_ptree loss p (stretched k p) in
  let a = Sofo.Optim.update_sketch params_ptree ~lr:1.0 ~damping sk_raw p in
  let b = Sofo.Optim.update_sketch params_ptree ~lr:1.0 ~damping sk_str p in
  check_arr ~eps:1e-9 ~msg:"whitened step, float64 leaf" (to_array a.w) b.w;
  check_arr ~eps:1e-6 ~msg:"whitened step, float32 leaf" (to_array a.v) b.v;
  (* and the same two draws without the whitening are two different steps, so
     the assertion above is not passing by accident *)
  let z (sk : (Nx.host params, Nx.host) Sofo.sketch) =
    Sofo.Optim.coordinates ~damping sk.ggn sk.c
  in
  let sa = Sofo.Optim.apply params_ptree ~k sk_raw.dirs (z sk_raw) in
  let sb = Sofo.Optim.apply params_ptree ~k sk_str.dirs (z sk_str) in
  is_true
    ~msg:
      (Printf.sprintf
         "unwhitened, the same subspace gives two steps: %.3g apart, %.3g long"
         (max_abs Infix.(sa.w - sb.w))
         (max_abs Infix.(sa.w - p.w)))
    (max_abs Infix.(sa.w - sb.w) > 0.01 *. max_abs Infix.(sa.w - p.w))

let test_whitening_refuses_a_rank_deficient_gram () =
  (* The eager path: no inverse square root exists for a singular Gram, and the
     solve says so instead of returning infinities. *)
  let gram = zeros f64 [| k; k |] in
  let ggn = eye f64 k in
  let c = ones f64 [| k |] in
  raises_match Exn.invalid_arg (fun () -> ignore (Sofo.Optim.coordinates ~gram ggn c))

let test_k_is_capped_at_the_parameter_count () =
  (* k orthonormal directions need k dimensions to live in. Asking for more
     lanes than there are float parameters is capped instead of producing a
     singular Gram matrix and failing in the update. *)
  let p = params () in
  let capacity = (d * o) + d in
  let requested = 2 * capacity in
  let sk = Sofo.sketch params_ptree loss p (sampler requested p) in
  equal ~msg:"the sketch spans at most the float parameters" int capacity sk.k;
  equal ~msg:"the directions are capped" int capacity (Nx.shape sk.dirs.w).(0);
  equal ~msg:"the non-float leaf follows the cap" int capacity (Nx.shape sk.dirs.tag).(0);
  ignore (Sofo.Optim.update_sketch params_ptree ~lr:0.1 sk p)

(* ── the state and the eager step ────────────────────────────────────────── *)

let test_next_advances_the_stream () =
  let st = Sofo.Optim.init ~key () in
  equal ~msg:"step 0" int 0 st.Sofo.Optim.step;
  let st1 = Sofo.Optim.next st in
  equal ~msg:"one step" int 1 st1.Sofo.Optim.step;
  is_true ~msg:"the key moves on" (key0 st1.Sofo.Optim.key <> key0 st.Sofo.Optim.key)

let test_step_decreases_the_loss_and_advances () =
  (* A damped subspace Newton step with η = 1 provably decreases a convex loss,
     so monotonicity is the invariant to check. How *fast* is a property of the
     problem: each step sees only the gradient's component in a random k-plane,
     so with k = 8 lanes over P = 16 parameters ten steps should take a real
     bite (with k = 3 the same ten steps move the loss by a few percent). *)
  let p = params () in
  let st = Sofo.Optim.init ~key () in
  (* A step reports the sketch of the parameters it was given, so the first
     call's loss is the initial one and the comparison is between consecutive
     calls. *)
  let rec go p st i prev best first =
    if i = 0
    then best, first
    else (
      let p, st, sk =
        Sofo.Optim.step
          params_ptree
          ~k:8
          ~lr:1.0
          ~damping:(`Absolute 0.0)
          st
          ~loss
          ~params:p
      in
      let l = item [] sk.loss in
      is_true
        ~msg:(Printf.sprintf "step %d decreases the loss (%.8g < %.8g)" (11 - i) l prev)
        (l < prev);
      equal ~msg:"the counter follows the calls" int (11 - i) st.Sofo.Optim.step;
      let first = if i = 10 then l else first in
      go p st (i - 1) l (Float.min best l) first)
  in
  let best, initial = go p st 10 Float.infinity Float.infinity Float.infinity in
  is_true
    ~msg:(Printf.sprintf "loss %.6g → best %.6g" initial best)
    (best < initial *. 0.5)

let test_step_is_reproducible () =
  let p = params () in
  let run () =
    let st = Sofo.Optim.init ~key () in
    List.fold_left
      (fun p i ->
         fst
           (Sofo.Optim.step params_ptree ~k ~lr:1.0 st ~loss ~params:p
            |> fun (p, _, _) -> p, i))
      p
      (List.init 3 Fun.id)
  in
  let a = run ()
  and b = run () in
  check_arr ~msg:"the same key replays the same run" (to_array a.w) b.w

let test_step_ignores_an_unobserved_term () =
  (* Law 6 again, here through a step: an unmarked term reaches the loss and C
     but adds no block, so the sketch the step returns has the marked loss's
     curvature. *)
  let p = params () in
  let st = Sofo.Optim.init ~key () in
  let leaky p = Infix.(loss p + (sum (square p.w) *$ 0.01)) in
  let _, _, sk = Sofo.Optim.step params_ptree ~k ~lr:1.0 st ~loss:leaky ~params:p in
  let _, _, clean = Sofo.Optim.step params_ptree ~k ~lr:1.0 st ~loss ~params:p in
  check_arr
    ~msg:"the unobserved ridge contributes no curvature"
    (to_array clean.ggn)
    sk.ggn;
  is_false
    ~msg:"but it does reach the loss"
    (Float.equal (item [] sk.loss) (item [] clean.loss))

(* ── the compiled half ───────────────────────────────────────────────────── *)

(* The compiled half's loss takes the aux; these tests have nothing beside the
   parameters to put in one, so the aux tree is [Nx.Ptree.unit]. *)
let loss_c p () = loss p

(* [Sofo.Optim.sketch_jit] compiles the whole (key, aux, params) computation
   with [Rune.jit] and hands back the function to call. *)
let sketch_step = Sofo.Optim.sketch_jit ~k params_ptree Nx.Ptree.unit loss_c

let test_compiled_sketch_matches_the_eager_one () =
  let p = params () in
  let out = sketch_step ~key ~aux:() p in
  let sk = sketch_at p in
  (* jit fuses kernels, so the numbers match the eager sketch to floating
     point — the float32 leaf in this loss sits at ~1e-7. *)
  check_arr ~eps:1e-6 ~msg:"loss" (to_array out.loss) sk.loss;
  check_arr ~rel:1e-5 ~msg:"C" (to_array out.c) sk.c;
  check_arr ~rel:1e-5 ~msg:"G̃" (to_array out.ggn) sk.ggn;
  check_arr ~eps:1e-12 ~msg:"Θ is the same subspace" (to_array out.dirs.w) (thetas_of p).w;
  (* and with damping, the update is the same map; it also advances the state
     it was given, so the next step's sketch cannot reuse this one's subspace *)
  let st = Sofo.Optim.init ~key () in
  let update_step = Sofo.Optim.update_jit params_ptree in
  let a, st' = update_step ~lr:0.5 ~damping:(`Relative_from_top 1e-3) st p out in
  equal ~msg:"the compiled update advances the state" int 1 st'.Sofo.Optim.step;
  is_true ~msg:"and the stream with it" (key0 st'.Sofo.Optim.key <> key0 st.Sofo.Optim.key);
  let b =
    Sofo.Optim.update_sketch params_ptree ~lr:0.5 ~damping:(`Relative_from_top 1e-3) sk p
  in
  (* The compiled update's step on the parameters is a compiled program, so
     its float32 leaf agrees with the eager one up to float32 rounding. *)
  check_arr ~eps:1e-6 ~msg:"compiled update" (to_array a.w) b.w;
  check_arr ~rel:1e-5 ~msg:"compiled update (float32)" (to_array a.v) b.v;
  equal ~msg:"compiled update leaves the tag" string (to_string a.tag) (to_string b.tag)

(* A curvature computed from the prediction is a *captured* tensor: the
   mark's rule closes over it, and a rule must not use a value the
   differentiation tracks. [Rune.detach] is what makes the curvature a constant
   of the forward pass; without it a compiled sketch raises
   "Rune.custom_jvp: the rule uses a value its own differentiation tracks".
   [Sofo.mse] and [Sofo.sse] detach their weights for this reason. *)
let loss_of_a_prediction_curvature p =
  let y = Infix.(x *@ p.w) in
  let d = Infix.(y - targets) in
  let h = Rune.detach (full_like y (2.0 /. float_of_int (numel y))) in
  let curv = Sofo.Curv.hvp ~y (fun v -> Infix.(h * v)) in
  let l = mean Infix.(d * d) in
  Sofo.observe ~y ~curv l;
  l

let test_compiled_sketch_with_a_prediction_curvature () =
  let step =
    Sofo.Optim.sketch_jit ~k params_ptree Nx.Ptree.unit (fun p () ->
      loss_of_a_prediction_curvature p)
  in
  let p = params () in
  let out = step ~key ~aux:() p in
  let sk = Sofo.sketch params_ptree loss_of_a_prediction_curvature p (thetas_of p) in
  check_arr ~eps:1e-6 ~msg:"loss" (to_array out.loss) sk.loss;
  check_arr
    ~rel:1e-5
    ~msg:"G̃ from a curvature of the prediction"
    (to_array out.ggn)
    sk.ggn

let test_cholesky_whitening_matches_eigh () =
  (* Cholesky whitening [Q = L⁻¹] differs from symmetric [Z^{-1/2}] only by an
     orthogonal rotation, so [coordinates ~gram] produces the exact same
     unwhitened coordinates [z] as solving in the [Z^{-1/2}] basis. *)
  let p = params () in
  let step = Sofo.Optim.sketch_jit ~k:6 params_ptree Nx.Ptree.unit loss_c in
  let out = step ~key ~aux:() p in
  let k = (Nx.shape out.c).(0) in
  let c =
    create f64 [| k |] (Array.init k (fun i -> if i mod 2 = 0 then 1.0 else -0.5))
  in
  let via_chol =
    Sofo.Optim.coordinates ~damping:(`Absolute 0.1) ~gram:out.gram out.ggn c
  in
  let via_eigh =
    let w, u = eigh float64 out.gram in
    let q = Infix.(u * reshape [| 1; k |] (rsqrt (abs w)) *@ transpose u) in
    let zw =
      Sofo.Optim.coordinates
        ~damping:(`Absolute 0.1)
        Infix.(q *@ (out.ggn *@ transpose q))
        Infix.(q *@ c)
    in
    Infix.(transpose q *@ zw)
  in
  check_arr ~eps:1e-9 ~msg:"Cholesky whitening matches eigh" (to_array via_eigh) via_chol

let test_compiled_whitening_refuses_a_dependent_custom_set () =
  (* Two custom tangents that are the same direction span one dimension
     between them, so the Gram has no positive-definite Cholesky factor and
     the update raises rather than returning NaNs. *)
  let p = params () in
  let t =
    { w = full f64 [| d; o |] 1.0
    ; v = full f32 [| d; 1 |] 2.0
    ; tag = zeros Nx.int32 [| 2 |]
    }
  in
  let custom = Sofo.Optim.tangents params_ptree [ t; t ] in
  let step = Sofo.Optim.step_jit ~k:4 params_ptree Nx.Ptree.unit loss_c in
  let st = Sofo.Optim.init ~key () in
  raises_match Exn.invalid_arg (fun () -> ignore (step ~lr:0.1 ~custom ~aux:() st p))

let test_compiled_k_is_capped () =
  let p = params () in
  let capacity = (d * o) + d in
  let requested = 2 * capacity in
  let step = Sofo.Optim.sketch_jit ~k:requested params_ptree Nx.Ptree.unit loss_c in
  let update_step = Sofo.Optim.update_jit params_ptree in
  let out = step ~key ~aux:() p in
  equal ~msg:"C is capped" int capacity (Nx.shape out.c).(0);
  equal ~msg:"the Gram is capped" int capacity (Nx.shape out.gram).(0);
  equal ~msg:"the directions are capped" int capacity (Nx.shape out.dirs.w).(0);
  ignore (update_step ~lr:0.1 (Sofo.Optim.init ~key ()) p out)

let test_step_uses_custom () =
  let p = params () in
  let st = Sofo.Optim.init ~key () in
  let custom = Sofo.Optim.tangents params_ptree (custom_tangents ()) in
  let _, _, sk =
    Sofo.Optim.step
      params_ptree
      ~k:8
      ~lr:1.0
      ~damping:(`Absolute 0.0)
      ~custom
      st
      ~loss
      ~params:p
  in
  equal ~msg:"the step keeps the total lane count" int 8 (Nx.shape sk.dirs.w).(0);
  for i = 0 to 1 do
    check_arr
      ~msg:(Printf.sprintf "the step keeps custom w lane %d" i)
      (to_array (slice [ Nx.I i ] custom.w))
      (slice [ Nx.I i ] sk.dirs.w);
    check_arr
      ~msg:(Printf.sprintf "the step keeps custom v lane %d" i)
      (to_array (slice [ Nx.I i ] custom.v))
      (slice [ Nx.I i ] sk.dirs.v)
  done

let test_jitted_sketch_matches_eager () =
  (* [sketch_jit] compiles the computation; jit fuses kernels, so the numbers
     agree with an eager sketch up to floating point. Calling it again replays
     the same program: the same key gives the same numbers, a new key draws a
     new subspace. *)
  let p = params () in
  let eager = Sofo.sketch params_ptree loss p (thetas_of p) in
  let jitted = sketch_step ~key ~aux:() p in
  let again = sketch_step ~key ~aux:() p in
  (* jit fuses kernels, so the numbers agree to floating point rather than
     exactly — and the float32 leaf in this loss sits at ~1e-7. The subspace
     itself is drawn by the same generator, so it agrees to rounding. *)
  check_arr ~eps:1e-6 ~msg:"loss" (to_array eager.loss) jitted.loss;
  check_arr ~rel:1e-5 ~msg:"C" (to_array eager.c) jitted.c;
  check_arr ~rel:1e-5 ~msg:"G̃" (to_array eager.ggn) jitted.ggn;
  check_arr ~eps:1e-12 ~msg:"Θ" (to_array eager.dirs.w) jitted.dirs.w;
  check_arr ~eps:1e-12 ~msg:"a replay is exact" (to_array jitted.loss) again.loss;
  (* one compilation, fresh subspaces: a different key is a different Θ from
     the same program *)
  let other = sketch_step ~key:(Nx.Rng.fold_in key 1) ~aux:() p in
  is_false
    ~msg:"a new key draws a new subspace"
    (max_abs Infix.(other.dirs.w - jitted.dirs.w) = 0.0)

let test_compiled_custom_is_an_input () =
  (* [custom] is an input leaf, not a captured value: one compiled step sees a
     new custom set when it is called with one. *)
  let p = params () in
  let k = 4 in
  let step = Sofo.Optim.sketch_jit ~k params_ptree Nx.Ptree.unit loss_c in
  let first = Sofo.Optim.tangents params_ptree (custom_tangents ()) in
  let second =
    Sofo.Optim.tangents
      params_ptree
      [ { w = full f64 [| d; o |] 3.0
        ; v = full f32 [| d; 1 |] (-2.0)
        ; tag = zeros Nx.int32 [| 2 |]
        }
      ; { w = full f64 [| d; o |] 0.125
        ; v = full f32 [| d; 1 |] 0.75
        ; tag = zeros Nx.int32 [| 2 |]
        }
      ]
  in
  let out1 = step ~key ~aux:() ~custom:first p in
  let out2 = step ~key ~aux:() ~custom:second p in
  check_arr
    ~msg:"the first call uses its custom set"
    (to_array first.w)
    (concatenate ~axis:0 [ slice [ Nx.I 0 ] out1.dirs.w; slice [ Nx.I 1 ] out1.dirs.w ]);
  check_arr
    ~msg:"the second call uses the new one"
    (to_array second.w)
    (concatenate ~axis:0 [ slice [ Nx.I 0 ] out2.dirs.w; slice [ Nx.I 1 ] out2.dirs.w ]);
  is_true
    ~msg:"the compiled step did not capture the first set"
    (max_abs Infix.(slice [ Nx.I 0 ] out1.dirs.w - slice [ Nx.I 0 ] out2.dirs.w) > 0.0)

let test_compiled_custom_matches_eager () =
  let p = params () in
  let custom = Sofo.Optim.tangents params_ptree (custom_tangents ()) in
  let out = sketch_step ~key ~aux:() ~custom p in
  let dirs = Sofo.Optim.directions params_ptree ~key ~custom ~k p in
  let eager = Sofo.sketch params_ptree loss p dirs in
  check_arr ~eps:1e-6 ~msg:"loss" (to_array eager.loss) out.loss;
  check_arr ~rel:1e-5 ~msg:"C" (to_array eager.c) out.c;
  check_arr ~eps:1e-6 ~rel:1e-5 ~msg:"G̃" (to_array eager.ggn) out.ggn;
  check_arr ~eps:1e-12 ~msg:"Θ" (to_array dirs.w) out.dirs.w

let test_compiled_loop_trains () =
  (* The deployment end to end: one [step_jit] built outside the loop,
     replaying the sketch and shift while solving the k×k system eagerly. *)
  let p = params () in
  let k = 8 in
  let step = Sofo.Optim.step_jit ~k params_ptree Nx.Ptree.unit loss_c in
  let st = Sofo.Optim.init ~key () in
  let rec go p st i prev best first =
    if i = 0
    then best, first
    else (
      let p, st, sk = step ~lr:1.0 ~damping:(`Absolute 0.0) ~aux:() st p in
      let l = item [] sk.loss in
      is_true
        ~msg:(Printf.sprintf "step %d decreases the loss (%.8g < %.8g)" (9 - i) l prev)
        (l < prev);
      equal ~msg:"the update advances the state" int (9 - i) st.Sofo.Optim.step;
      let first = if i = 8 then l else first in
      go p st (i - 1) l (Float.min best l) first)
  in
  let best, initial = go p st 8 Float.infinity Float.infinity Float.infinity in
  is_true
    ~msg:(Printf.sprintf "loss %.6g → best %.6g" initial best)
    (best < initial *. 0.5)

let test_step_jit_matches_eager_step () =
  let p = params () in
  let k = 6 in
  let st = Sofo.Optim.init ~key () in
  let p_jit, st_jit, sk_jit =
    Sofo.Optim.step_jit ~k params_ptree Nx.Ptree.unit loss_c ~lr:0.5 ~aux:() st p
  in
  let p_eager, st_eager, sk_eager =
    Sofo.Optim.step params_ptree ~k ~lr:0.5 st ~loss ~params:p
  in
  equal ~msg:"step counter matches" int st_eager.step st_jit.step;
  check_arr ~eps:1e-6 ~msg:"loss matches" (to_array sk_eager.loss) sk_jit.loss;
  check_arr ~eps:1e-6 ~msg:"updated w matches" (to_array p_eager.w) p_jit.w;
  check_arr ~rel:1e-5 ~msg:"updated v matches" (to_array p_eager.v) p_jit.v;
  let z = ones f64 [| k |] in
  check_arr
    ~eps:1e-12
    ~msg:"sk.apply matches"
    (to_array (sk_eager.apply z).w)
    (sk_jit.apply z).w

(* ── the aux input ───────────────────────────────────────────────────────── *)

(* What a loss reads besides the parameters: here, a shift added to the
   targets. Leaves like this ride the input tree, so a compiled step reads a
   new one as an ordinary input. *)
module Aux = struct
  type (_, 'd) t = { shift : 'd Nx.float64_t (* [o] *) } [@@deriving ptree]
end

module Aux_c = struct
  type t = (Nx.host Nx.float64_t, Nx.host) Aux.t

  let ptree : (t, Nx.host) Nx.Ptree.t = Nx.Ptree.instantiate (module Aux)
end

let loss_with_aux p (a : (Nx.host Nx.float64_t, Nx.host) Aux.t) =
  Sofo.mse ~target:Infix.(targets + a.shift) Infix.(x *@ p.w)

let test_compiled_aux_reaches_the_loss () =
  (* The aux is an input, not a parameter: a new one is a new problem for a
     program already compiled, and it changes nothing about what is
     differentiated — the step still annihilates C. *)
  let p = params () in
  let step = Sofo.Optim.sketch_jit ~k params_ptree Aux_c.ptree loss_with_aux in
  let update_step = Sofo.Optim.update_jit params_ptree in
  let aux = { Aux.shift = create f64 [| o |] [| 1.0; -0.5; 0.25 |] } in
  let out = step ~key ~aux p in
  (* the same numbers as an eager sketch with the aux closed over *)
  let eager = Sofo.sketch params_ptree (fun p -> loss_with_aux p aux) p (sampler k p) in
  check_arr ~eps:1e-6 ~msg:"loss, aux in the tree" (to_array eager.loss) out.loss;
  check_arr ~rel:1e-5 ~msg:"C, aux in the tree" (to_array eager.c) out.c;
  check_arr ~rel:1e-5 ~msg:"G̃, aux in the tree" (to_array eager.ggn) out.ggn;
  (* a different aux, same program, same key: a different loss *)
  let other = step ~key ~aux:{ Aux.shift = zeros f64 [| o |] } p in
  is_false
    ~msg:"a new aux is a new loss"
    (Float.equal (item [] other.loss) (item [] out.loss));
  (* and the loss is still exactly quadratic in the parameters, whatever the
     aux held: no damping and unit lr must annihilate C at the new ones *)
  let p', _ =
    update_step ~lr:1.0 ~damping:(`Absolute 0.0) (Sofo.Optim.init ~key ()) p out
  in
  let after = Sofo.sketch params_ptree (fun p -> loss_with_aux p aux) p' (sampler k p) in
  is_true
    ~msg:(Printf.sprintf "|C'| = %.3g at the new parameters" (max_abs after.c))
    (max_abs after.c < 1e-9);
  is_true ~msg:"the loss decreased" (item [] after.loss < item [] out.loss)

let tests =
  [ group
      "directions"
      [ test
          "shapes, dtypes and leaves without directions"
          test_directions_shapes_and_non_float_leaves
      ; test "Θ is a pure function of the key" test_directions_are_pure_in_the_key
      ; test "apply picks the lanes" test_apply_picks_lanes
      ; test "apply agrees with the sketch's" test_apply_agrees_with_the_sketch
      ; test "tangents stacks a list" test_tangents_stack_a_list
      ; test "custom lanes are completed" test_directions_completes_custom
      ; test "custom lanes can fill k" test_directions_custom_fills_k
      ; test "bad custom sets are rejected" test_directions_reject_bad_custom
      ; test "a caller's key derives no lane" test_a_caller_draw_is_never_a_lane
      ]
  ; group
      "the solve"
      [ test "identity curvature" test_coordinates_identity
      ; test "diagonal curvature and damping" test_coordinates_diagonal
      ; test
          "a singular direction is damped"
          test_coordinates_survives_a_singular_direction
      ; test
          "an uninvertible spectrum raises"
          test_coordinates_rejects_a_spectrum_it_cannot_invert
      ; test "the solve compiles" test_coordinates_compiles
      ]
  ; group
      "the update"
      [ test
          "annihilates the sketched gradient"
          test_update_annihilates_the_sketched_gradient
      ; test "respects the learning rate" test_update_respects_the_learning_rate
      ; test
          "keeps dtypes, skips non-float leaves"
          test_update_leaves_dtypes_and_non_float_leaves_alone
      ; test "damping shortens the step" test_update_uses_damping
      ]
  ; group
      "whitening the basis"
      [ test "gram accumulates leafwise" test_gram_of_constant_directions
      ; test "k is capped at the parameter count" test_k_is_capped_at_the_parameter_count
      ; test "a singular Gram is refused" test_whitening_refuses_a_rank_deficient_gram
      ; test
          "the step does not depend on the basis"
          test_whitening_makes_the_step_independent_of_the_basis
      ]
  ; group
      "the state and the eager step"
      [ test "next advances the stream" test_next_advances_the_stream
      ; test
          "step decreases the loss and advances"
          test_step_decreases_the_loss_and_advances
      ; test "step is reproducible" test_step_is_reproducible
      ; test "step uses the custom set" test_step_uses_custom
      ; test
          "an unobserved term adds no block to a step"
          test_step_ignores_an_unobserved_term
      ]
  ; group
      "the compiled half"
      [ test
          "compiled sketch matches the eager one"
          test_compiled_sketch_matches_the_eager_one
      ; test
          "a curvature of the prediction compiles"
          test_compiled_sketch_with_a_prediction_curvature
      ; test "jitted sketch matches eager" test_jitted_sketch_matches_eager
      ; test "custom is a compiled input" test_compiled_custom_is_an_input
      ; test "compiled k is capped" test_compiled_k_is_capped
      ; test "Cholesky whitening matches eigh" test_cholesky_whitening_matches_eigh
      ; test
          "compiled whitening refuses a dependent set"
          test_compiled_whitening_refuses_a_dependent_custom_set
      ; test "compiled custom matches eager" test_compiled_custom_matches_eager
      ; test "a compiled loop trains" test_compiled_loop_trains
      ; test "step_jit matches eager step" test_step_jit_matches_eager_step
      ; test "aux reaches the loss" test_compiled_aux_reaches_the_loss
      ]
  ]

let () = exit (run "sofo optim" tests)
