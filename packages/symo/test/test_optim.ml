(*---------------------------------------------------------------------------
  Copyright (c) 2026 The SYMO authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The damped optimizer.

   The two damped inverses of [Solve] are checked on known operators, the
   metric's per-sample averaging on a two-sample batch, the exchange identity
   [S_g = H S_w H] on the orbit machinery, and the step on an invariant
   quadratic against the blocks it is built from. A small two-layer fixture then
   trains with [Rune.value_and_grad]. *)

open Base
open Nx
open Windtrap
open Symo

(* One [2; 3] weight whose columns are permuted: the commutant is
   [M_2(R) ⊗ span {I_3, J_3}], so a Hessian [A ⊗ (3 I + 0.7 J)] exercises the
   row-space structure that the blocks carry. *)
module Quad = struct
  type ('a, _) t = { w : 'a } [@@deriving ptree]

  let dims : (int list, _) t = { w = [ 2; 3 ] }
  let symmetries : (Symmetry.spec list, _) t = { w = [ Id; Perm 0 ] }
end

module Q = Make (Quad)

let relu x = maximum x (zeros_like x)

(* A two-layer MLP with a hidden-permutation symmetry: the same group element
   permutes the rows of [w1] and the columns of [w2]. *)
module Mlp = struct
  type ('a, _) t =
    { w1 : 'a
    ; w2 : 'a
    }
  [@@deriving ptree]

  let dims : (int list, _) t = { w1 = [ 3; 2 ]; w2 = [ 1; 3 ] }

  let symmetries : (Symmetry.spec list, _) t =
    { w1 = [ Perm 0; Id ]; w2 = [ Id; Perm 0 ] }
end

module M = Make (Mlp)

let mat32 shape values = create float32 shape values

let check ~msg ~tol expected got =
  equal ~msg (array (float tol)) (to_array expected) (to_array got)

(* The large Hessian [A ⊗ C] of the quadratic, as a 6×6 matrix: [a] is 2×2
   and [c] is 3×3. *)
let kron23 a c =
  let a = to_array a
  and c = to_array c in
  create
    float32
    [| 6; 6 |]
    (Array.init 36 ~f:(fun k ->
       let row = k / 6
       and col = Int.rem k 6 in
       let r1 = row / 3
       and r2 = Int.rem row 3 in
       let c1 = col / 3
       and c2 = Int.rem col 3 in
       a.((r1 * 2) + c1) *. c.((r2 * 3) + c2)))

(* ------------------------------------------------------------------------
   Tests
   ------------------------------------------------------------------------ *)

let test_schedules () =
  let s v = scalar float32 v in
  equal ~msg:"momentum" (float 1e-6) 1.5 (item [] (Optim.ema ~beta:0.5 (s 2.) (s 1.)));
  equal ~msg:"debias" (float 1e-6) 6.0 (item [] (Optim.debias (s 0.5) (s 3.)));
  equal ~msg:"counter decay" (float 1e-6) 0.05 (item [] (Optim.bump_tensor (s 0.1) 0.5));
  equal ~msg:"counter floor" (float 1e-6) 1e-4 (item [] (Optim.bump_tensor (s 1e-6) 0.5))

let test_taylor_estimator () =
  let sigma_w = mat32 [| 2; 2 |] [| 1.5; 0.2; 0.2; 0.8 |] in
  let a = mat32 [| 2; 2 |] [| 2.0; 0.3; 0.3; 1.2 |] in
  let sigma_g = Infix.(a *@ sigma_w *@ transpose a) in
  let h_inv = Solve.hessian_inverse ~relative_damping:0.0 sigma_w sigma_g in
  let h = Solve.hessian ~relative_damping:0.0 sigma_w sigma_g in
  check ~msg:"H_inv is the inverse" ~tol:1e-4 (eye float32 2) Infix.(h_inv *@ a);
  check ~msg:"H H_inv = I" ~tol:1e-4 (eye float32 2) Infix.(h *@ h_inv);
  (* Damping regularises a singular sigma_w without producing NaNs. *)
  let singular = mat32 [| 2; 2 |] [| 1.0; 1.0; 1.0; 1.0 |] in
  let sigma_g0 = zeros float32 [| 2; 2 |] in
  let regularized = Solve.hessian_inverse ~relative_damping:1e-3 singular sigma_g0 in
  is_true
    ~msg:"damped singular solve is finite"
    (Array.for_all (to_array regularized) ~f:Float.is_finite)

(* The optimizer's preconditioner: [(S_g^{1/2} + λI)^{-1}] inverts the damped
   root, its gain is capped at [1/λ] (so the step is bounded and always a
   descent direction), a large damping tends to a scaled identity (SGD), and
   rank-one or slightly indefinite estimates stay finite. *)
let test_preconditioner () =
  let lam = 0.1 in
  let sg = mat32 [| 2; 2 |] [| 1.5; 0.2; 0.2; 0.8 |] in
  let p = Solve.damped_inverse_root ~damping:lam sg in
  let root =
    let w, u = eigh float64 (cast float64 sg) in
    let z = Nx.sqrt (cast float32 w) in
    let u = cast float32 u in
    Infix.(u * reshape [| 1; -1 |] z *@ transpose u)
  in
  check
    ~msg:"P (S_g^1/2 + lam I) = I"
    ~tol:1e-4
    (eye float32 2)
    Infix.(p *@ Infix.(root + (eye float32 2 *$ lam)));
  check ~msg:"P is symmetric" ~tol:1e-6 p (transpose p);
  let w, _ = eigh float64 (cast float64 p) in
  let max_gain = item [] (max w) in
  let cap = 1. /. lam in
  is_true ~msg:"the gain is capped at 1/lam" Float.(max_gain <= cap +. 1e-4);
  (* The cap is attained on a rank-one estimate: the zero direction is the
     one the damping regularises. *)
  let rank1 = mat32 [| 2; 2 |] [| 1.; 1.; 1.; 1. |] in
  let w1, _ =
    eigh float64 (cast float64 (Solve.damped_inverse_root ~damping:lam rank1))
  in
  let rank1_gain = item [] (Nx.max w1) in
  is_true
    ~msg:"a singular estimate attains the cap"
    Float.(Float.abs (rank1_gain -. cap) < 1e-3);
  (* At small damping the preconditioner is the whitening, [P S_g P = I]. *)
  let p0 = Solve.damped_inverse_root ~damping:1e-6 sg in
  check
    ~msg:"small damping is S_g^{-1/2}"
    ~tol:1e-3
    (eye float32 2)
    Infix.(p0 *@ sg *@ transpose p0);
  let big = Solve.damped_inverse_root ~damping:1e8 sg in
  let scale = 1. /. 1e8 in
  check ~msg:"large damping tends to SGD" ~tol:1e-9 Infix.(eye float32 2 *$ scale) big;
  (* A rank-one estimate carries no pseudo-inverse branch ... *)
  is_true
    ~msg:"rank-one estimate is finite"
    (Array.for_all
       (to_array (Solve.damped_inverse_root ~damping:1e-3 rank1))
       ~f:Float.is_finite);
  (* ... and one with a negative eigenvalue from roundoff is projected. *)
  let indefinite = mat32 [| 2; 2 |] [| 1.; 2.; 2.; 1. |] in
  is_true
    ~msg:"indefinite estimate is projected"
    (Array.for_all
       (to_array (Solve.damped_inverse_root ~damping:1e-2 indefinite))
       ~f:Float.is_finite);
  is_true
    ~msg:"non-positive damping is refused"
    (match Solve.damped_inverse_root ~damping:0. sg with
     | exception Invalid_argument _ -> true
     | _ -> false)

(* The linear form: [(S_g + λI)^{-1}] inverts the damped spectrum, with the
   gain capped at [1/λ], a rank-one estimate still finite, and the same limit
   to a scaled identity (SGD). *)
let test_linear_preconditioner () =
  let lam = 0.1 in
  let sg = mat32 [| 2; 2 |] [| 1.5; 0.2; 0.2; 0.8 |] in
  let p = Solve.damped_inverse ~damping:lam sg in
  let shifted = Infix.(sg + (eye float32 2 *$ lam)) in
  check ~msg:"P (S_g + lam I) = I" ~tol:1e-4 (eye float32 2) Infix.(p *@ shifted);
  let w, _ = eigh float64 (cast float64 p) in
  let max_gain = item [] (max w) in
  let cap = 1. /. lam in
  is_true ~msg:"the linear gain is capped at 1/lam" Float.(max_gain <= cap +. 1e-4);
  let rank1 = mat32 [| 2; 2 |] [| 1.; 1.; 1.; 1. |] in
  let w1, _ = eigh float64 (cast float64 (Solve.damped_inverse ~damping:lam rank1)) in
  let rank1_gain = item [] (Nx.max w1) in
  is_true
    ~msg:"a singular estimate attains the linear cap"
    Float.(Float.abs (rank1_gain -. cap) < 1e-3);
  let big = Solve.damped_inverse ~damping:1e8 sg in
  let scale = 1. /. 1e8 in
  check
    ~msg:"large linear damping tends to SGD"
    ~tol:1e-9
    Infix.(eye float32 2 *$ scale)
    big;
  is_true
    ~msg:"rank-one linear estimate is finite"
    (Array.for_all
       (to_array (Solve.damped_inverse ~damping:1e-3 rank1))
       ~f:Float.is_finite);
  let indefinite = mat32 [| 2; 2 |] [| 1.; 2.; 2.; 1. |] in
  is_true
    ~msg:"indefinite linear estimate is projected"
    (Array.for_all
       (to_array (Solve.damped_inverse ~damping:1e-2 indefinite))
       ~f:Float.is_finite);
  is_true
    ~msg:"non-positive linear damping is refused"
    (match Solve.damped_inverse ~damping:0. sg with
     | exception Invalid_argument _ -> true
     | _ -> false)

let test_exchange_identity () =
  let a = mat32 [| 2; 2 |] [| 2.0; 0.5; 0.5; 1.0 |] in
  let c = Infix.((eye float32 3 *$ 3.0) + (ones float32 [| 3; 3 |] *$ 0.7)) in
  let h_large = kron23 a c in
  let delta = Nx.Rng.normal ~key:(Nx.Rng.key 1) float32 [| 2; 3 |] in
  (* A non-invariant offset: the orbit average removes the row means. *)
  let w = Infix.(delta - mean ~axes:[ 1 ] ~keepdims:true delta) in
  let g = Infix.(a *$ 3.0 *@ w) in
  let compiled = (Q.Second_order.large ()).w.(0) in
  let sw =
    compiled.dense_block
      ~factors:(Q.Second_order.factors_of_pair { Quad.w } { Quad.w }).w.(0)
  in
  let sg =
    compiled.dense_block
      ~factors:(Q.Second_order.factors_of_pair { Quad.w = g } { Quad.w = g }).w.(0)
  in
  let expected = Infix.(h_large *@ sw *@ h_large) in
  check ~msg:"S_g = H S_w H" ~tol:1e-4 expected sg

(* The damped step on the invariant quadratic: the parameters move by
   [-η P ḡ] with [P = (S_g^{1/2} + λI)^{-1}] of the assembled blocks, the step
   is bounded by [η‖ḡ‖/λ], and it descends. *)
let test_damped_step () =
  let a = mat32 [| 2; 2 |] [| 2.0; 0.5; 0.5; 1.0 |] in
  let theta_star = create float32 [| 2; 3 |] [| 0.4; 0.4; 0.4; -0.2; -0.2; -0.2 |] in
  let delta = Nx.Rng.normal ~key:(Nx.Rng.key 2) float32 [| 2; 3 |] in
  let w = Infix.(delta - mean ~axes:[ 1 ] ~keepdims:true delta) in
  let theta = Infix.(theta_star + w) in
  let g = Infix.(a *$ 3.0 *@ w) in
  let lam = 0.1 in
  let eta = 1.0 in
  let config : Q.config =
    { learning_rate = Some eta; beta_1 = 0.0; beta_2 = 0.0; damping = lam; form = `Root }
  in
  let state = Q.init ~config { Quad.w = theta } in
  let samples = { Quad.w = unsqueeze ~axes:[ 0 ] g } in
  let next = Q.step ~config ~state ~grads:{ Quad.w = g } ~samples in
  (* The same step built from the blocks of [S_g], independently of the
     optimizer. *)
  let blocks =
    Q.Second_order.blocks_of_factors
      (Q.Second_order.factors_of_pair { Quad.w = g } { Quad.w = g })
  in
  let p = Solve.damped_inverse_root_blocks ~damping:lam blocks in
  let pg =
    (Q.Second_order.apply ~factors:(Q.Second_order.factors_of_blocks p) { Quad.w = g }).w
  in
  check ~msg:"the step is eta P g" ~tol:1e-5 Infix.(theta - (pg *$ eta)) next.theta.w;
  (* The linear form solves the same blocks with the other damping shape. *)
  let linear : Q.config = { config with form = `Inverse } in
  let next_linear =
    Q.step
      ~config:linear
      ~state:(Q.init ~config:linear { Quad.w = theta })
      ~grads:{ Quad.w = g }
      ~samples
  in
  let p_linear = Solve.damped_inverse_blocks ~damping:lam blocks in
  let pg_linear =
    (Q.Second_order.apply
       ~factors:(Q.Second_order.factors_of_blocks p_linear)
       { Quad.w = g })
      .w
  in
  check
    ~msg:"the linear step is eta P g"
    ~tol:1e-5
    Infix.(theta - (pg_linear *$ eta))
    next_linear.theta.w;
  let step = Infix.(next.theta.w - theta) in
  let norm x = Float.sqrt (item [] (sum Infix.(x * x))) in
  is_true
    ~msg:"the step is bounded by eta |g| / lam"
    Float.(norm step <= (eta *. norm g /. lam) +. 1e-4);
  is_true ~msg:"the step descends" Float.(item [] (sum Infix.(g * step)) < 0.);
  let loss x = Infix.(sum (x * (a *$ 3.0 *@ x)) *$ 0.5) in
  is_true ~msg:"loss decreased" Float.(item [] (loss next.theta.w) < item [] (loss theta));
  (* [learning_rate = None] measures without shifting the parameters. *)
  let measure : Q.config = { config with learning_rate = None } in
  let measured =
    Q.step
      ~config:measure
      ~state:(Q.init ~config:measure { Quad.w = theta })
      ~grads:{ Quad.w = g }
      ~samples
  in
  check ~msg:"measure-only keeps theta" ~tol:1e-6 theta measured.theta.w

(* The metric is the mean of the samples' orbit averages, with no mean
   subtraction: two samples give the average of their projected outer products,
   one sample gives the projection of its own, and [ggn] gives one sample per
   output element, the gradient of that element. *)
let test_metric () =
  let config : Q.config =
    { learning_rate = None; beta_1 = 0.0; beta_2 = 0.0; damping = 0.1; form = `Root }
  in
  let theta = create float32 [| 2; 3 |] [| 0.4; 0.3; 0.5; -0.2; 0.1; -0.3 |] in
  let g1 = create float32 [| 2; 3 |] [| 1.0; -0.5; 0.2; 0.3; 0.8; -0.6 |] in
  let g2 = create float32 [| 2; 3 |] [| -0.2; 0.7; 0.1; 0.5; -0.4; 0.2 |] in
  let packed g =
    Q.Second_order.pack (Q.Second_order.factors_of_pair { Quad.w = g } { Quad.w = g })
  in
  let metric samples =
    let state = Q.init ~config { Quad.w = theta } in
    let mid = Q.prepare ~config ~state ~grads:{ Quad.w = g1 } ~samples in
    mid.Q.Mid.sigma_g
  in
  let two =
    { Quad.w = concatenate ~axis:0 [ unsqueeze ~axes:[ 0 ] g1; unsqueeze ~axes:[ 0 ] g2 ]
    }
  in
  check
    ~msg:"the metric averages the samples"
    ~tol:1e-5
    Infix.((packed g1 + packed g2) *$ 0.5)
    (metric two);
  check
    ~msg:"one sample is its own outer product"
    ~tol:1e-6
    (packed g1)
    (metric { Quad.w = unsqueeze ~axes:[ 0 ] g1 });
  (* [ggn] of the identity output is one unit direction per element. *)
  let samples = Q.ggn ~outputs:(fun p -> p.Quad.w) { Quad.w = g1 } in
  List.iter (List.range 0 6) ~f:(fun k ->
    let row = slice [ Nx.I k; Nx.A; Nx.A ] samples.Quad.w |> reshape [| -1 |] in
    let unit = reshape [| -1 |] (eye float32 6 |> fun e -> slice [ Nx.I k ] e) in
    check ~msg:"a GGN sample is one output's gradient" ~tol:1e-6 unit row)

(* [ggn ~cotangents] replaces the unit basis with explicit probes. For the
   identity output the pullback of a cotangent is that cotangent, so the
   samples are the probes themselves; a wrong shape is refused. *)
let test_ggn_cotangents () =
  let theta = create float32 [| 2; 3 |] [| 0.4; 0.3; 0.5; -0.2; 0.1; -0.3 |] in
  let cotangents =
    create
      float32
      [| 2; 2; 3 |]
      [| 1.; -2.; 3.; -4.; 5.; -6.; 7.; -8.; 9.; -10.; 11.; -12. |]
  in
  let samples = Q.ggn ~cotangents ~outputs:(fun p -> p.Quad.w) { Quad.w = theta } in
  check ~msg:"the samples are the probes" ~tol:1e-6 cotangents samples.Quad.w;
  raises_match (Exn.invalid_arg ~sub:"cotangents") (fun () ->
    ignore
      (Q.ggn
         ~cotangents:(zeros float32 [| 2; 3 |])
         ~outputs:(fun p -> p.Quad.w)
         { Quad.w = theta }));
  raises_match (Exn.invalid_arg ~sub:"cotangents") (fun () ->
    ignore
      (Q.ggn
         ~cotangents:(zeros float32 [| 3; 2; 2 |])
         ~outputs:(fun p -> p.Quad.w)
         { Quad.w = theta }))

(* ------------------------------------------------------------------------
   End-to-end fixture
   ------------------------------------------------------------------------ *)

let xs = Nx.Rng.normal ~key:(Nx.Rng.key 7) float32 [| 8; 2 |]

let ys =
  let w = mat32 [| 2; 1 |] [| 1.0; -0.5 |] in
  Infix.((xs *@ w) + (Nx.Rng.normal ~key:(Nx.Rng.key 8) float32 [| 8; 1 |] *$ 0.05))

let mlp_forward (p : (Nx.host Nx.float32_t, Nx.host) Mlp.t) =
  Infix.(relu (xs *@ transpose p.w1) *@ transpose p.w2)

let mlp_loss p =
  let open Infix in
  let d = mlp_forward p - ys in
  mean (d * d)

let test_end_to_end () =
  let params =
    { Mlp.w1 = Nx.Rng.normal ~key:(Nx.Rng.key 9) float32 [| 3; 2 |]
    ; w2 = Nx.Rng.normal ~key:(Nx.Rng.key 10) float32 [| 1; 3 |]
    }
  in
  let config = M.default ~learning_rate:(Some 0.5) ~damping:1e-1 in
  let state = M.init ~config params in
  let loss params = item [] (mlp_loss params) in
  let before = loss params in
  let state =
    List.fold (List.range 0 20) ~init:state ~f:(fun state _ ->
      let _, grads = Rune.value_and_grad M.ptree mlp_loss state.M.State.theta in
      let samples = M.ggn ~outputs:mlp_forward state.M.State.theta in
      M.step ~config ~state ~grads ~samples)
  in
  is_true ~msg:"loss decreased" Float.(loss state.M.State.theta < before)

(* Transport across widths: the assembled blocks of an operator estimated at
   one hidden size are the blocks of its re-encoding at another. *)
let test_transport_blocks () =
  let theta =
    { Mlp.w1 = Nx.Rng.normal ~key:(Nx.Rng.key 41) float32 [| 3; 2 |]
    ; w2 = Nx.Rng.normal ~key:(Nx.Rng.key 42) float32 [| 1; 3 |]
    }
  in
  let factors = M.Second_order.factors_of_pair theta theta in
  let blocks = M.Second_order.blocks_of_factors factors in
  let wide = { Mlp.w1 = [ 5; 2 ]; w2 = [ 1; 5 ] } in
  let transported = M.Second_order.transport ~dims:wide factors in
  let blocks_wide = M.Second_order.blocks_of_factors transported in
  List.iter2_exn blocks blocks_wide ~f:(fun a b ->
    check ~msg:"transported blocks" ~tol:1e-4 a b)

(* A set of its own over the host's device: its arrays are not host values,
   so a step there places the compiled tables beside them and brings the
   solve's result back. The kernels are the host's, so it computes what a
   step on the host computes. *)
module Other = (val Nx.devices (Nx.Devices.to_list Nx.Host.v))

let test_other_set () =
  let config : M.config =
    { learning_rate = Some 0.5
    ; beta_1 = 0.9
    ; beta_2 = 0.99
    ; damping = 1e-1
    ; form = `Root
    }
  in
  let tree k =
    { Mlp.w1 = Nx.Rng.normal ~key:(Nx.Rng.key k) float32 [| 3; 2 |]
    ; w2 = Nx.Rng.normal ~key:(Nx.Rng.key (k + 1)) float32 [| 1; 3 |]
    }
  in
  let theta = tree 61
  and grads = tree 63 in
  let other x = Nx.Ptree.place (module Mlp) Other.on x in
  let two_steps ~theta ~grads =
    let samples =
      { Mlp.w1 = unsqueeze ~axes:[ 0 ] grads.Mlp.w1
      ; w2 = unsqueeze ~axes:[ 0 ] grads.Mlp.w2
      }
    in
    let state = M.init ~config theta in
    let state = M.step ~config ~state ~grads ~samples in
    M.step ~config ~state ~grads ~samples
  in
  let on_host = two_steps ~theta ~grads in
  let on_other = two_steps ~theta:(other theta) ~grads:(other grads) in
  check ~msg:"w1" ~tol:1e-6 on_host.theta.w1 on_other.theta.w1;
  check ~msg:"w2" ~tol:1e-6 on_host.theta.w2 on_other.theta.w2;
  check ~msg:"sigma_g_avg" ~tol:1e-6 on_host.sigma_g_avg on_other.sigma_g_avg;
  check ~msg:"beta_2_t" ~tol:1e-6 on_host.beta_2_t on_other.beta_2_t

let tests =
  [ test "EMA and debias schedules" test_schedules
  ; test "Taylor estimator inverts a known operator" test_taylor_estimator
  ; test "damped inverse square root" test_preconditioner
  ; test "damped linear inverse" test_linear_preconditioner
  ; test "exchange identity S_g = H S_w H" test_exchange_identity
  ; test "damped step on an invariant quadratic" test_damped_step
  ; test "the metric averages samples and the GGN gives per-output gradients" test_metric
  ; test "explicit cotangents replace the unit basis" test_ggn_cotangents
  ; test "transport preserves the blocks" test_transport_blocks
  ; test "end-to-end MLP training" test_end_to_end
  ; test "a step on another set equals the host's" test_other_set
  ]

let () = Stdlib.exit (run "symo optim" tests)
