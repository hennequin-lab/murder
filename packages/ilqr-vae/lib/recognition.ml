(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Ilqr_vae authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Base
open Nx
open Types

(* A recognition model is the [q] of the VAE: a distribution over a trial's
   latent variables, conditioned on its observations. What varies between
   iLQR-VAE and LFADS is only how that distribution is built, so the two live
   behind one interface here and a model carries whichever of them the user
   chose.

   {1 The latents}

   A trial's latents are the initial state [x0] (shape [n]) and the inputs
   [u_0 … u_{T-1}] (shape [T; m]). A sample batch is {!type-samples}: [x0] of
   shape [[n_samples; n]] and [u] of shape [[n_steps; n_samples; m]]. A
   mini-batch of trials puts its leading axes in front of every one of those
   shapes, so [u] becomes [[batch…; n_steps; n_samples; m]], and one tensor of
   data [[batch…; n_steps; n_output]] drives all of them: the recognition maps
   one trial's encoder over the flattened batch with [Rune.vmap].

   {1 What a recognition provides}

   - {!val-infer}: reparameterized draws of the latents together with the
     value of [log q] at those draws;
   - {!val-mean}: the posterior mean, for prediction and diagnostics;
   - {!val-log_prob}: [log q] at given latents, for diagnostics, importance
     weighting, or a KL estimated from a fixed set of draws.

   {!val-log_prob} takes the trial's data because both recognitions condition
   on it: iLQR's mean solves a control problem on it, and LFADS's encoder
   reads it.

   {1 Parameters}

   A recognition owns its parameters, in its own record type: the covariance
   factors for iLQR, the encoder and controller networks for LFADS. They are
   a field of {!Model.params} and are learned together with the rest of the
   model. The recognition is a value, not a module: {!module-Iilqr} and
   {!module-Lfads} are constructors of such values, and a new architecture is
   a record literal. *)

(* {1 Interface types} *)

(** The generative model as a recognition sees it: the dimensions, the
    dynamics, the likelihood and the encoder prior. A subset of {!Model.t},
    built by {!Model.generative}, so that this module does not depend on the
    model.

    The components appear here as their descriptions. A recognition reads the
    maps and the structures, and the parameters those maps take arrive with
    {!type-gparams}. The generative prior over inputs is not part of this view
    at all (only {!Elbo} reads it), and neither is the initial-state prior,
    which is a parameter and so lives in {!type-gparams}. *)
type ('w, 'd, 'l, 'e, 's) generative =
  { dtype : (float, 'w) Nx.dtype
  ; n : int
  ; m : int
  ; n_steps : int
  ; n_output : int
  ; dynamics : ('w, 'd, 's) Dynamics.t
  ; likelihood : ('w, 'l, 's) Likelihood.t
  ; encoder_prior : ('w, 'e, 's) Prior.t (** the prior of the iLQR cost, [p̃] *)
  }

(** The corresponding parameters, a subset of {!Model.params}. The type
    parameter ['w] is phantom; it keeps the shape of the type parallel to
    {!type-generative}.

    [initial_prior] is the boundary condition of the encoder's control
    problem, so it is a term of the cost the solve differentiates. *)
type ('w, 'd, 'l, 'e, 's) gparams =
  { dynamics : 'd
  ; likelihood : 'l
  ; encoder_prior : 'e
  ; initial_prior : (('w, 's) value, 's) Initial.params
  }

(** One reparameterized draw of a trial's latents: the initial state, of shape
    [[n_samples; n]], and the inputs, of shape [[n_steps; n_samples; m]]. *)
type ('w, 's) samples =
  { x0 : ('w, 's) value
  ; u : ('w, 's) value
  }

(** A draw together with the value of [log q] at it, of shape
    [[n_samples]] — one scalar per draw. This is what {!Elbo} consumes. *)
type ('w, 's) posterior =
  { x0 : ('w, 's) value
  ; u : ('w, 's) value
  ; log_prob : ('w, 's) value
  }

(** The Gaussian the encoder's local quadratic model puts on the initial
    state: a mean and a precision, both [[n]], so that its inverse — the
    covariance the analogous linear model's posterior would have — is what the
    recognition draws its initial states from. A recognition reports one when
    it infers the initial state and [None] when it fixes [x_0 = 0]. *)
type ('w, 's) initial =
  { mean : ('w, 's) value
  ; precision : ('w, 's) value
  }

(** The dimensions a recognition is built for. {!Model.make} takes [n_steps]
    from here and checks the rest against the other components. *)
type dims =
  { n : int
  ; m : int
  ; n_steps : int
  ; n_output : int
  }

(** How a recognition whose mean solves an iterative problem reaches it.

    Build one with {!adaptive} or {!fixed} and pass it as [~solve] wherever a
    recognition is asked for a mean: the choice is a value, not the presence or
    absence of an iteration count, because it selects behaviour. A
    recognition without an iterative inner solve ignores it. *)
type solve =
  | Adaptive of
      { max_iter : int option
      ; conv_threshold : float option
      }
  | Fixed of
      { iters : int
      ; alphas : float list option
      ; damping : Dilqr.Damping.t
      ; c1 : float option
      ; conv_threshold : float option
      }

(** [adaptive ?max_iter ?conv_threshold ()] stops when the solve converges,
    with the solver's own defaults. Its stopping rule reads scalars on the
    host, so it runs eagerly: it cannot be traced or compiled.

    Raises [Invalid_argument] if [max_iter] is not positive. *)
let adaptive ?max_iter ?conv_threshold () =
  Option.iter max_iter ~f:(fun n ->
    if n <= 0 then invalid_arg "Recognition.adaptive: max_iter must be positive");
  Adaptive { max_iter; conv_threshold }

(** [fixed ?alphas ?damping ?c1 ?conv_threshold ~iters ()] runs at most
    [iters] iterations with tensor-only control flow: traceable and
    compilable, its implicit gradient included. The inner solve stops earlier
    when it has converged — as tightly as [conv_threshold] asks — and a batch
    of trials stops when its last member has. [alphas] is the line-search step
    list, [damping] what the solve does about the model's curvature
    ({!Dilqr.Damping.default} unless given) and [c1] the line-search constant.

    Raises [Invalid_argument] if [iters] is not positive. *)
let fixed ?alphas ?(damping = Dilqr.Damping.default) ?c1 ?conv_threshold ~iters () =
  if iters <= 0 then invalid_arg "Recognition.fixed: iters must be positive";
  Fixed { iters; alphas; damping; c1; conv_threshold }

let default = Adaptive { max_iter = None; conv_threshold = None }

(** A recognition model over parameters ['r]. Everything but {!type-dims},
    {!field-name} and {!field-infers_inputs} is a function of the current
    parameters, the way the constructors of {!Dynamics}, {!Prior} and
    {!Likelihood} are. *)
type ('w, 'd, 'l, 'e, 'r, 's) t =
  { dims : dims
  ; infers_inputs : bool
    (** [true] when [q] carries an input factor. A recognition that leaves the
        inputs at the point mass at zero ([Recognition.Lfads]'s
        [~with_inputs:false]) has none: {!Elbo} then drops the input prior's
        term, because pricing a point mass is not part of the bound. *)
  ; name : string (** for diagnostics *)
  ; structure : ('r, 's) Nx.Ptree.t (** the structure of the parameters *)
  ; init : ?key:'s Nx.Rng.key -> (float, 'w) Nx.dtype -> 'r
    (** the parameter value a fresh model starts from, made at the placement
        the description was made at *)
  ; infer :
      ('w, 'd, 'l, 'e, 's) generative
      -> ('w, 'd, 'l, 'e, 's) gparams
      -> params:'r
      -> ?solve:solve
      -> n_samples:int
      -> key:'s Nx.Rng.key
      -> ('w, 's) value
      -> ('w, 's) posterior
    (** [infer gen gp ~params ?solve ~n_samples ~key data] draws [n_samples]
        latent trajectories from [q(· | data)] and evaluates [log q] at each of
        them. [solve] picks the inner solver of a recognition that has one;
        see {!type-solve}. *)
  ; mean :
      ('w, 'd, 'l, 'e, 's) generative
      -> ('w, 'd, 'l, 'e, 's) gparams
      -> params:'r
      -> ?solve:solve
      -> ('w, 's) value
      -> ('w, 's) samples
    (** [mean gen gp ~params data] is the posterior mean — a single
        deterministic latent trajectory, shaped like one member of a sample
        batch ([n_samples = 1]). *)
  ; log_prob :
      ('w, 'd, 'l, 'e, 's) generative
      -> ('w, 'd, 'l, 'e, 's) gparams
      -> params:'r
      -> ?solve:solve
      -> ('w, 's) value
      -> ('w, 's) samples
      -> ('w, 's) value
    (** [log_prob gen gp ~params data s] is [log q(s | data)], summed over
        the latents: one value per member of a batch. *)
  }

let make ~dims ~infers_inputs ~name ~structure ~init ~infer ~mean ~log_prob () =
  { dims; infers_inputs; name; structure; init; infer; mean; log_prob }

let dims (r : ('w, 'd, 'l, 'e, 'r, 's) t) = r.dims
let infers_inputs (r : ('w, 'd, 'l, 'e, 'r, 's) t) = r.infers_inputs
let name (r : ('w, 'd, 'l, 'e, 'r, 's) t) = r.name
let structure (r : ('w, 'd, 'l, 'e, 'r, 's) t) = r.structure
let init ?key dtype (r : ('w, 'd, 'l, 'e, 'r, 's) t) = r.init ?key dtype

(* {1 Helpers} *)

let log_2pi = Float.log (2.0 *. Float.pi)
let infer (type w d l e r) (recog : (w, d, l, e, r, 's) t) = recog.infer
let mean (type w d l e r) (recog : (w, d, l, e, r, 's) t) = recog.mean
let log_prob (type w d l e r) (recog : (w, d, l, e, r, 's) t) = recog.log_prob

(** [gparams_structure gen] is the [Nx.Ptree.t] of {!type-gparams} at [gen]:
    the same structure the model gives its own parameters, with only the
    paths a recognition reads. *)
let gparams_structure (type w d l e) (gen : (w, d, l, e, 's) generative)
  : ((w, d, l, e, 's) gparams, 's) Nx.Ptree.t
  =
  Nx.Ptree.v (fun c r ->
    let open Nx.Ptree.Walk in
    let dynamics =
      field c "dynamics" (structure (Dynamics.structure gen.dynamics)) r.dynamics
    in
    let likelihood =
      field c "likelihood" (structure (Likelihood.structure gen.likelihood)) r.likelihood
    in
    let encoder_prior =
      field
        c
        "encoder_prior"
        (structure (Prior.structure gen.encoder_prior))
        r.encoder_prior
    in
    let initial_prior =
      field c "initial_prior" (structure (Initial.structure ())) r.initial_prior
    in
    { dynamics; likelihood; encoder_prior; initial_prior })

let shape_string shape =
  String.concat ~sep:"; " (Array.to_list (Array.map shape ~f:Int.to_string))

let check_data ~n_steps ~n_output data =
  let shape = Nx.shape data in
  if
    Array.length shape <> 2
    || (not (Int.equal shape.(0) n_steps))
    || not (Int.equal shape.(1) n_output)
  then
    invalid_arg
      (Printf.sprintf
         "Recognition: one trial's data must be [%d; %d], got [%s]"
         n_steps
         n_output
         (shape_string shape))

(* [data_batch_dims ~n_steps ~n_output data] is the leading trial axes of
   [data], whose last two axes must be [n_steps] and [n_output]. It is [||]
   for one trial [n_steps; n_output] and [| batch |] for a mini-batch
   [batch; n_steps; n_output]; more leading axes are allowed and treated as
   one flattened batch. *)
let data_batch_dims ~n_steps ~n_output data =
  let shape = Nx.shape data in
  let rank = Array.length shape in
  if
    rank < 2
    || (not (Int.equal shape.(rank - 2) n_steps))
    || not (Int.equal shape.(rank - 1) n_output)
  then
    invalid_arg
      (Printf.sprintf
         "Recognition: data must be [n_steps; n_output] or [batch…; n_steps; n_output] \
          with n_steps = %d and n_output = %d, got [%s]"
         n_steps
         n_output
         (shape_string shape));
  let dims = Array.sub shape ~pos:0 ~len:(rank - 2) in
  if Array.exists dims ~f:(fun d -> d <= 0)
  then
    invalid_arg
      (Printf.sprintf
         "Recognition: every batch axis of the data must be positive, got [%s]"
         (shape_string shape));
  dims

let batch_size dims = Array.fold dims ~init:1 ~f:( * )
let append_shape front tail = Array.concat [ front; tail ]

let check_shape ~what expected t =
  let got = Nx.shape t in
  if not (Array.equal Int.equal got expected)
  then
    invalid_arg
      (Printf.sprintf
         "Recognition: %s must be [%s], got [%s]"
         what
         (shape_string expected)
         (shape_string got))

(* The [Rune.vmap] rules below map one trial's recognition over a flattened
   batch. Trial axes lead, then the horizon, then the sample axis: [x0] is
   [batch…; n_samples; n], [u] is [batch…; n_steps; n_samples; m] and
   [log_prob] is [batch…; n_samples]. *)
let flat_x0 ~dims ~n_samples ~n x0 =
  check_shape ~what:"x0" (append_shape dims [| n_samples; n |]) x0;
  reshape [| batch_size dims; n_samples; n |] x0

let unflat_x0 ~dims ~n_samples ~n x0 = reshape (append_shape dims [| n_samples; n |]) x0

let flat_u ~dims ~n_steps ~n_samples ~m u =
  let expected = append_shape dims [| n_steps; n_samples; m |] in
  check_shape ~what:"u" expected u;
  reshape [| batch_size dims; n_steps; n_samples; m |] u

let unflat_u ~dims ~n_steps ~n_samples ~m u =
  reshape (append_shape dims [| n_steps; n_samples; m |]) u

let unflat_log_prob ~dims ~n_samples log_prob =
  reshape (append_shape dims [| n_samples |]) log_prob

(* [check_samples ~caller ~n_steps ~n ~m s] requires one trial's latents to
   have the shapes a draw has: [x0] [[n_samples; n]] and [u]
   [[n_steps; n_samples; m]]. Every recogniser's [log_prob] takes latents from
   the caller, so a wrong shape must be reported here rather than broadcast
   into a wrong answer. *)
let check_samples ~caller ~n_steps ~n ~m (s : ('w, 's) samples) =
  let x0_shape = Nx.shape s.x0 in
  if Array.length x0_shape <> 2 || not (Int.equal x0_shape.(1) n)
  then
    invalid_arg
      (Printf.sprintf
         "%s: x0 must be [n_samples; %d], got [%s]"
         caller
         n
         (shape_string x0_shape));
  let n_samples = x0_shape.(0) in
  let u_shape = Nx.shape s.u in
  if not (Array.equal Int.equal u_shape [| n_steps; n_samples; m |])
  then
    invalid_arg
      (Printf.sprintf
         "%s: u must be [%d; %d; %d] for an x0 of [%d; %d], got [%s]"
         caller
         n_steps
         n_samples
         m
         n_samples
         n
         (shape_string u_shape))

(* The structures of a posterior and of samples, as the pairs
   [(x0, (u, log_prob))] and [(x0, u)], for the [Rune.vmap]s below; the
   [_pair] functions convert at the map's boundary. *)
let posterior_structure () = Nx.Ptree.(pair tensor (pair tensor tensor))
let posterior_to_pair (p : (_, _) posterior) = p.x0, (p.u, p.log_prob)
let posterior_of_pair (x0, (u, log_prob)) : (_, _) posterior = { x0; u; log_prob }
let samples_structure () = Nx.Ptree.(pair tensor tensor)
let samples_to_pair (s : (_, _) samples) = s.x0, s.u
let samples_of_pair (x0, u) : (_, _) samples = { x0; u }

(* [stack_posterior] collects one-trial results into the public mini-batch
   shapes. The inputs carry no trial axis and are stacked on a leading one;
   the trial axes lead the horizon in the result. This is the eager path for
   a recognition whose solve is not traceable. *)
let stack_posterior
      (type w)
      ~dims
      ~n_samples
      ~n
      ~n_steps
      ~m
      (ps : (w, 's) posterior array)
  : (w, 's) posterior
  =
  let stack f = Nx.stack ~axis:0 (Array.to_list (Array.map ps ~f)) in
  { x0 = unflat_x0 ~dims ~n_samples ~n (stack (fun p -> p.x0))
  ; u = unflat_u ~dims ~n_steps ~n_samples ~m (stack (fun p -> p.u))
  ; log_prob = unflat_log_prob ~dims ~n_samples (stack (fun p -> p.log_prob))
  }

let stack_samples (type w) ~dims ~n_samples ~n ~n_steps ~m (ss : (w, 's) samples array)
  : (w, 's) samples
  =
  let stack f = Nx.stack ~axis:0 (Array.to_list (Array.map ss ~f)) in
  { x0 = unflat_x0 ~dims ~n_samples ~n (stack (fun s -> s.x0))
  ; u = unflat_u ~dims ~n_steps ~n_samples ~m (stack (fun s -> s.u))
  }

(* [scaled_randn ~at ?key ~sigma dtype shape] is a normal draw of standard
   deviation [sigma] at [at], from [key] when given and from the current
   random scope otherwise. *)
let scaled_randn ~at ?key ~sigma dtype shape =
  let draw =
    match key with
    | Some key -> Nx.Rng.normal_at at ~key dtype shape
    | None -> Nx.Rng.normal_at at dtype shape
  in
  Infix.(draw *$ sigma)

(* [split2 ~axis t] splits [t] into two equal halves along [axis]. The
   readouts below always emit a mean and a log-variance head side by side. *)
let split2 ~axis t =
  match split ~axis 2 t with
  | [ a; b ] -> a, b
  | _ -> assert false

(* [diagonal_logp ~mean ~log_variances x] is the log density of a diagonal
   Gaussian, one value per row of [x]: the form the encoder and the controller
   readouts give their draws. *)
let diagonal_logp ~mean ~log_variances x =
  Density.logp
    ~mean
    ~covariance:(Density.Diagonal { log_stds = Infix.(log_variances *$ 0.5) })
    x

(* {1 iLQR recognition} *)

(** The iLQR-VAE recognition: the mean is the solution of a finite-horizon
    optimal control problem over [x_0] and [u_0 … u_{T−1}], and the covariance
    is either the Kronecker product of a factor over time and a factor over
    input dimensions paired with the marginal Gaussian over [x_0], or the local
    quadratic model's own joint Gaussian.

    {b The initial state.} The encoder's problem prices [x_0] in its step-0
    running loss with the model's {!Initial} prior and the solve optimizes it
    jointly with the controls: one solve returns the joint mode, and [x_0] is a
    solve output whose gradient is the solve's own implicit VJP. Its marginal
    covariance is [exp (2 log_scale) · P⁻¹], [P] the marginal Hessian of the
    encoder's cost in [x_0], which is the exact posterior precision of a
    linear model and the Gauss-Newton one otherwise.

    {b The covariance.} {!type-kind} selects it. {!constructor-Kron} is the
    paper's two learned factors over the inputs paired with the marginal
    Gaussian over [x_0]; {!constructor-Laplace} is the local model's joint
    Gaussian over [(x_0, u)], one per trial, built from the factors the Riccati
    pass at the solution already holds ({!Dilqr.Lqr.Laplace}) and scaled by one
    learned scalar.

    Curvature factors of the local model are taken stopped in both the draws
    and the density, and the learned covariance parameters are stopped in the
    bound's density so the gradient reaches them through the sampled latents
    only. *)
module Iilqr = struct
  (** Which covariance [q] carries over the latents. *)
  type kind =
    | Kron of
        { sigma2_time : float (** the variance the factor over the horizon starts at *)
        ; sigma2_space : float
          (** the variance the factor over the input dimensions starts at *)
        }
    (** [Σ_time ⊗ Σ_space]: two learned factors, shared by every trial, and
        a scalar scale for the initial state's own Gaussian. *)
    | Laplace of { damping : float }
    (** the local quadratic model's Gaussian, one per trial: the
        truncation point's message of the Riccati pass, which the solve
        computes anyway. [damping] regularizes that pass (a solve's own
        device), so that a model whose [Q_uu] is not positive definite
        still has a Gaussian; [0.] is the undamped Laplace, which is NaN
        there. *)

  (** The recognition's parameters: its covariance. *)
  type ('a, 's) params =
    | Kron of
        { space : ('a, 's) Covariance.params
          (** the factor over input dimensions, [m]-dimensional *)
        ; time : ('a, 's) Covariance.params (** the factor over the horizon *)
        ; initial_log_scale : 'a
          (** a scalar: the log of the scale of the initial state's covariance,
              [exp (2 initial_log_scale) · P⁻¹] *)
        }
    | Laplace of
        { log_scale : 'a
          (** a scalar: one scale for every block of the local model's
              Gaussian, [exp (2 log_scale) · (P⁻¹, Q_uu,0⁻¹ …)]. One scalar
              rather than one per step keeps the family stationary in the
              horizon, which is what the local model's shape already is. *)
        ; damping : float [@ptree.skip] (** the pass's damping, not learned *)
        }
  [@@deriving ptree]

  let structure () =
    Nx.Ptree.instantiate
      (module struct
        type ('a, 's) t = ('a, 's) params

        let walk = walk_params
      end)

  (** [kron ?sigma2_time ?sigma2_space ()] is the factorized covariance, whose
      two factors start at [sigma2_time · I] and [sigma2_space · I] — [1.] each
      by default, which is the recognition's. Raises [Invalid_argument] if
      either is not positive. *)
  let kron ?(sigma2_time = 1.0) ?(sigma2_space = 1.0) () : kind =
    if not (Float.( > ) sigma2_time 0.0 && Float.( > ) sigma2_space 0.0)
    then
      invalid_arg "Recognition.Iilqr.kron: sigma2_time and sigma2_space must be positive";
    Kron { sigma2_time; sigma2_space }

  (** [laplace ?damping ()] is the local model's covariance, with the pass
      damped by [damping] ([0.], the undamped model, by default). *)
  let laplace ?(damping = 0.0) () : kind =
    if Float.( < ) damping 0.0
    then invalid_arg "Recognition.Iilqr.laplace: damping must not be negative";
    Laplace { damping }

  let initial_controls (type w) (gen : (w, _, _, _, 's) generative) ~at u_init =
    match u_init with
    | None -> Array.init gen.n_steps ~f:(fun _ -> zeros_at at gen.dtype [| gen.m |])
    | Some u ->
      if
        Array.length (Nx.shape u) <> 2
        || (not (Int.equal (Nx.shape u).(0) gen.n_steps))
        || not (Int.equal (Nx.shape u).(1) gen.m)
      then invalid_arg "Recognition.Iilqr: u_init must be [n_steps; m]";
      Array.init gen.n_steps ~f:(fun k -> get [ k ] u)

  (** [problem gen ?verbose data] is the encoder's control problem for one
      trial: horizon [n_steps], state [n], control [m], free initial state
      priced by the initial-state prior at step 0, dynamics from
      [gen.dynamics], running loss the encoder prior minus the likelihood and
      terminal loss the last observation's likelihood. The trial's data is
      captured by the losses. The problem's parameters are
      {!Recognition.gparams}, so {!Dilqr} differentiates the solve with
      respect to the dynamics, the likelihood, the encoder prior and the
      initial-state prior. *)
  let problem
        (type w d l e)
        (gen : (w, d, l, e, 's) generative)
        ?(verbose = false)
        (data : (w, 's) value)
    : (w, (w, d, l, e, 's) gparams, 's) Dilqr.Problem.t
    =
    let n = gen.n
    and m = gen.m
    and t_steps = gen.n_steps
    and n_output = gen.n_output
    and dtype = gen.dtype in
    check_data ~n_steps:t_steps ~n_output data;
    let zero = scalar_at (beside data) dtype 0.0
    and one = scalar_at (beside data) dtype 1.0 in
    let last = get [ t_steps - 1 ] data in
    (* The running loss at step [k] carries the encoder prior on [u_k], the
       initial-state prior on [x_0] at step 0, and — from step 1 on — the
       likelihood of [o_{k−1}] at [x_k]; the terminal loss carries the last
       observation. [o] is selected at the traced step index with [Nx.take],
       clamped so that step 0 reads a valid row and is then replaced by the
       initial-state prior. *)
    let running_loss
          (theta : (w, d, l, e, 's) gparams)
          ~(k : (w, 's) value)
          ~(x : (w, 's) value)
          ~(u : (w, 's) value)
      =
      let prior_term =
        Infix.(-Prior.logp_t gen.encoder_prior theta.encoder_prior ~k ~u)
      in
      let index = maximum Infix.(k - one) zero in
      (* [take] with a 0-d [indices] removes the axis, so the row is
         [n_output]. *)
      let o = take ~axis:0 (cast int64 index) data in
      let likelihood_term =
        Infix.(-Likelihood.logp_t gen.likelihood theta.likelihood ~k ~x ~o)
      in
      let initial_term = neg (Initial.logp theta.initial_prior x) in
      Infix.(prior_term + where (Nx.equal k zero) initial_term likelihood_term)
    in
    let final_loss (theta : (w, d, l, e, 's) gparams) ~(x : (w, 's) value) =
      neg
        (Likelihood.logp_t
           gen.likelihood
           theta.likelihood
           ~k:(scalar_at (beside data) dtype (Float.of_int t_steps))
           ~x
           ~o:last)
    in
    { Dilqr.Problem.dtype
    ; n
    ; m
    ; horizon = t_steps
    ; free_initial = true
    ; verbose
    ; params = gparams_structure gen
    ; dynamics = (fun theta ~k ~x ~u -> Dynamics.dyn gen.dynamics theta.dynamics ~k ~x ~u)
    ; running_loss
    ; final_loss
    }

  (* [initial_guess gp] is the state the free solve starts from: the prior's
     mean, which is the model's own answer before it has seen the trial's
     data. *)
  let initial_guess (type w) (gp : (w, _, _, _, 's) gparams) =
    gp.initial_prior.Initial.mean

  (* [damping_of params] is the local model's damping: zero for the Kronecker
     covariance, which reads no factor of the local model. *)
  let damping_of (type w) (params : ((w, 's) value, 's) params) =
    match params with
    | Kron _ -> None
    | Laplace { damping; _ } -> if Float.equal damping 0.0 then None else Some damping

  (* [local problem gp params ~xs ~us] is the local quadratic model at the
     solution trajectory: the initial state's marginal Gaussian, the full
     Laplace Gaussian centred on the solve's own trajectory [(xs, us)], and the
     stopped tape it was built from.

     The curvature factors ([tape], [feedback], [quu_chol], [initial.precision])
     are values of the local model rather than functions of the parameters the
     bound follows, so the linearization and the Riccati pass are run on
     detached inputs. The mean of the Gaussian is the solve's own [(xs, us)]
     with zero feedforward offset, so both [x_0] and [u] carry the solve's
     implicit VJP and nothing differentiates through the Riccati recursion or
     the Cholesky factorizations. *)
  let local
        (type w theta)
        (problem : (w, theta, 's) Dilqr.Problem.t)
        (gp : theta)
        (params : ((w, 's) value, 's) params)
        ~(xs : (w, 's) value array)
        ~(us : (w, 's) value array)
    =
    let gp_s = Nx.Ptree.map problem.Dilqr.Problem.params (fun _ t -> Rune.detach t) gp in
    let xs_s = Array.map xs ~f:Rune.detach in
    let us_s = Array.map us ~f:Rune.detach in
    let tape = Dilqr.Solver.blocks problem gp_s xs_s us_s in
    let mu =
      Option.map (damping_of params) ~f:(fun damping ->
        scalar_like (Array.get xs_s 0) damping)
    in
    let nominal_s : (float, w, 's) Dilqr.Lqr.solution =
      { xs = stack ~axis:0 (Array.to_list xs_s); us = stack ~axis:0 (Array.to_list us_s) }
    in
    let gaussian = Dilqr.Lqr.Laplace.make ?mu tape ~nominal:nominal_s ~prior:None in
    let precision =
      (Option.value_exn gaussian.Dilqr.Lqr.Laplace.initial).Dilqr.Lqr.precision
    in
    let initial : (w, 's) initial = { mean = Array.get xs 0; precision } in
    let nominal : (float, w, 's) Dilqr.Lqr.solution =
      { xs = stack ~axis:0 (Array.to_list xs); us = stack ~axis:0 (Array.to_list us) }
    in
    let gaussian =
      { gaussian with
        Dilqr.Lqr.Laplace.nominal
      ; feedforward = zeros_like gaussian.Dilqr.Lqr.Laplace.feedforward
      ; initial = Some { Dilqr.Lqr.mean = initial.mean; precision = initial.precision }
      }
    in
    initial, gaussian, tape

  (* [solve_from problem gen theta ?u_init ?solve ~at ~x0 ()] is one encoder
     solve from a given initial state: the trajectory's states and controls,
     unstacked. The problem is built by the caller. *)
  let solve_from
        (type w theta)
        (p : (w, theta, 's) Dilqr.Problem.t)
        (gen : (w, _, _, _, 's) generative)
        (theta : theta)
        ?u_init
        ?(solve = default)
        ~at
        ~(x0 : (w, 's) value)
        ()
    =
    let inputs : (_, _) Dilqr.Problem.Inputs.t =
      { theta; x0; us0 = initial_controls gen ~at u_init }
    in
    match solve with
    | Adaptive { max_iter; conv_threshold } ->
      Dilqr.split_taus p (Dilqr.solve_adaptive p ?max_iter ?conv_threshold inputs)
    | Fixed { iters; alphas; damping; c1; conv_threshold } ->
      Dilqr.split_taus
        p
        (Dilqr.solve_fixed p ~max_iters:iters ~damping ?alphas ?c1 ?conv_threshold inputs)

  (* The encoder control problem over precomputed observation potentials:
     [likelihood_shared] and [likelihood_trial] enter [Dilqr]'s parameter tree
     so the implicit VJP differentiates them, while [tc_one] holds detached
     state-independent terms. *)
  type ('d, 'sh, 'tp, 'e, 'i) solver_params =
    { dynamics : 'd
    ; likelihood_shared : 'sh
    ; likelihood_trial : 'tp
    ; encoder_prior : 'e
    ; initial_prior : 'i
    }

  let solver_params_structure
        (type w d l sh tp tc e)
        (gen : (w, d, l, e, 's) generative)
        (prep : (w, l, sh, tp, tc, 's) Likelihood.Prepared.spec)
    : ((d, sh, tp, e, ((w, 's) value, 's) Initial.params) solver_params, 's) Nx.Ptree.t
    =
    Nx.Ptree.v (fun c r ->
      let open Nx.Ptree.Walk in
      let dynamics =
        field c "dynamics" (structure (Dynamics.structure gen.dynamics)) r.dynamics
      in
      let likelihood_shared =
        field c "likelihood_shared" (structure prep.shared) r.likelihood_shared
      in
      let likelihood_trial =
        field c "likelihood_trial" (structure prep.trial_param) r.likelihood_trial
      in
      let encoder_prior =
        field
          c
          "encoder_prior"
          (structure (Prior.structure gen.encoder_prior))
          r.encoder_prior
      in
      let initial_prior =
        field c "initial_prior" (structure (Initial.structure ())) r.initial_prior
      in
      { dynamics; likelihood_shared; likelihood_trial; encoder_prior; initial_prior })

  let prepared_problem
        (type w d l sh tp tc e)
        (gen : (w, d, l, e, 's) generative)
        (prep : (w, l, sh, tp, tc, 's) Likelihood.Prepared.spec)
        ~at
        (tc_one : tc)
    : ( w
        , (d, sh, tp, e, ((w, 's) value, 's) Initial.params) solver_params
        , 's )
        Dilqr.Problem.t
    =
    let n = gen.n
    and m = gen.m
    and t_steps = gen.n_steps
    and dtype = gen.dtype in
    let zero = scalar_at at dtype 0.0
    and one = scalar_at at dtype 1.0 in
    let tc_last =
      Nx.Ptree.map prep.trial_const (fun _ t -> slice [ I (t_steps - 1) ] t) tc_one
    in
    let take_step ptree idx tree =
      Nx.Ptree.map ptree (fun _ t -> take ~axis:0 idx t) tree
    in
    let running_loss theta ~k ~x ~u =
      let prior_term =
        Infix.(-Prior.logp_t gen.encoder_prior theta.encoder_prior ~k ~u)
      in
      let index = cast int64 (maximum Infix.(k - one) zero) in
      let tp_k = take_step prep.trial_param index theta.likelihood_trial in
      let tc_k = take_step prep.trial_const index tc_one in
      let likelihood_term =
        Infix.(-prep.logp_t theta.likelihood_shared tp_k tc_k ~k ~x)
      in
      let initial_term = neg (Initial.logp theta.initial_prior x) in
      Infix.(prior_term + where (Nx.equal k zero) initial_term likelihood_term)
    in
    let final_loss theta ~x =
      let k = scalar_at at dtype (Float.of_int t_steps) in
      let tp_last =
        Nx.Ptree.map
          prep.trial_param
          (fun _ t -> slice [ I (t_steps - 1) ] t)
          theta.likelihood_trial
      in
      neg (prep.logp_t theta.likelihood_shared tp_last tc_last ~k ~x)
    in
    { Dilqr.Problem.dtype
    ; n
    ; m
    ; horizon = t_steps
    ; free_initial = true
    ; verbose = false
    ; params = solver_params_structure gen prep
    ; dynamics = (fun theta ~k ~x ~u -> Dynamics.dyn gen.dynamics theta.dynamics ~k ~x ~u)
    ; running_loss
    ; final_loss
    }

  let prepare_observations
        (type w l sh tp tc)
        (prep : (w, l, sh, tp, tc, 's) Likelihood.Prepared.spec)
        (likelihood_params : l)
        (data : (w, 's) value)
    =
    let sh, tp, tc = prep.prepare likelihood_params data in
    let tc = Nx.Ptree.map prep.trial_const (fun _ t -> Rune.detach t) tc in
    sh, tp, tc

  let slice_trial ptree i tree = Nx.Ptree.map ptree (fun _ t -> slice [ I i ] t) tree

  (* What one trial's encoder solve leaves q: the mean it is centred on, the
     initial state's marginal Gaussian, and — when the covariance is the local
     model's — the joint Gaussian itself with the stopped tape it was built
     from. *)
  type ('w, 's) solved =
    { mean_x0 : ('w, 's) value (** [n] *)
    ; mean_u : ('w, 's) value (** [n_steps; m] *)
    ; initial : ('w, 's) initial
    ; local :
        ((float, 'w, 's) Dilqr.Lqr.Laplace.t * (float, 'w, 's) Dilqr.Lqr.tape) option
    }

  let solve_prepared
        (type w d l sh tp tc e)
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        (prep : (w, l, sh, tp, tc, 's) Likelihood.Prepared.spec)
        ~(sh : sh)
        ~(tp : tp)
        ~(tc : tc)
        ~(params : ((w, 's) value, 's) params)
        ?u_init
        ?solve
        ~at
        ()
    =
    let p = prepared_problem gen prep ~at tc in
    let theta =
      { dynamics = gp.dynamics
      ; likelihood_shared = sh
      ; likelihood_trial = tp
      ; encoder_prior = gp.encoder_prior
      ; initial_prior = gp.initial_prior
      }
    in
    let laplace =
      match params with
      | Kron _ -> false
      | Laplace _ -> true
    in
    let x0 = initial_guess gp in
    let xs, us = solve_from p gen theta ?u_init ?solve ~at ~x0 () in
    let initial, gaussian, tape = local p theta params ~xs ~us in
    let mean_x0 = initial.mean
    and mean_u = gaussian.Dilqr.Lqr.Laplace.nominal.Dilqr.Lqr.us in
    { mean_x0
    ; mean_u
    ; initial
    ; local = (if laplace then Some (gaussian, tape) else None)
    }

  (* [solve_trial gen gp ~params ?u_init ?solve data] is one trial's encoder
     solution: the mean q is centred on, and the covariance's factors.

     The encoder's problem prices [x_0] in its step-0 running loss and the
     solve optimizes it jointly with the controls, so one solve returns the
     joint mode [(x_0⋆, u⋆)] and both carry the solve's implicit VJP. *)
  let solve_trial
        (type w d l e)
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~(params : ((w, 's) value, 's) params)
        ?u_init
        ?solve
        (data : (w, 's) value)
    =
    check_data ~n_steps:gen.n_steps ~n_output:gen.n_output data;
    let (Likelihood.Prepared.T prep) = Likelihood.prepared gen.likelihood in
    let sh, tp, tc = prepare_observations prep gp.likelihood data in
    solve_prepared gen gp prep ~sh ~tp ~tc ~params ?u_init ?solve ~at:(beside data) ()

  (** [posterior_mean gen gp ~params ?u_init ?solve data] is the mean of [q]
      over the inputs, of shape [[n_steps; m]] — the iLQR solution. [u_init]
      ([n_steps; m], zeros when omitted) is the initial guess and carries no
      gradient: the idealized solve does not depend on it. *)
  let posterior_mean gen gp ~params ?u_init ?solve data =
    let solved = solve_trial gen gp ~params ?u_init ?solve data in
    solved.mean_u

  (** [posterior_initial gen gp ~params ?u_init ?solve data] is the marginal
      Gaussian the local model implies for the initial state — its mean and
      precision. The mean is the joint mode of the encoder's cost over [x_0]
      and the inputs, which the solve returns; the precision is the same cost's
      marginal Hessian in [x_0], so its inverse is the covariance the analogous
      linear model's posterior would have, and the draws take it up to
      [exp (2 · log_scale)]. *)
  let posterior_initial gen gp ~params ?u_init ?solve data =
    let solved = solve_trial gen gp ~params ?u_init ?solve data in
    solved.initial

  (* [kron_factors params] is the two factors of the Kronecker covariance, the
     only covariance that has them. *)
  let kron_factors (type w) (params : ((w, 's) value, 's) params) =
    match params with
    | Kron { space; time; _ } -> space, time
    | Laplace _ ->
      invalid_arg
        "Recognition.Iilqr: the Laplace covariance has no Kronecker factors to read"

  (* [sample_u gen ~time ~space ~mu ~n_samples ~key] draws
     [u = mu + L_time xi L_spaceᵀ] with [xi] standard normal: [L_time] acts on
     the time axis and [L_spaceᵀ] on the input axis, so the draws have
     covariance [Σ_time ⊗ Σ_space]. *)
  let sample_u
        (type w)
        (gen : (w, _, _, _, 's) generative)
        ~(time : ((w, 's) value, 's) Covariance.params)
        ~(space : ((w, 's) value, 's) Covariance.params)
        ~mu
        ~n_samples
        ~key
    =
    if n_samples <= 0
    then invalid_arg "Recognition.Iilqr.sample_u: n_samples must be positive";
    let t_steps = gen.n_steps
    and m = gen.m in
    let l_time = Covariance.factor time in
    let l_space = Covariance.factor space in
    let xi = Nx.Rng.normal_at (beside mu) ~key gen.dtype [| t_steps; n_samples; m |] in
    let cols = n_samples * m in
    let along_time = Infix.(l_time *@ reshape [| t_steps; cols |] xi) in
    let noise =
      Infix.(reshape [| t_steps; n_samples; m |] along_time *@ matrix_transpose l_space)
    in
    Infix.(unsqueeze ~axes:[ 1 ] mu + noise)

  (* [log_prob_u gen ~time ~space ~mu u] is log q(u) for one trial's input
     sequence of shape [[n_steps; m]], or one value per sequence for a sample
     batch [[n_steps; n_samples; m]]. The quadratic form is evaluated with two
     triangular solves against the Cholesky factors. *)
  let log_prob_u
        (type w)
        (gen : (w, _, _, _, 's) generative)
        ~(time : ((w, 's) value, 's) Covariance.params)
        ~(space : ((w, 's) value, 's) Covariance.params)
        ~mu
        u
    =
    let t_steps = gen.n_steps
    and m = gen.m
    and dtype = gen.dtype in
    let shape = Nx.shape u in
    let rank = Array.length shape in
    if rank < 2 || not (Int.equal shape.(0) t_steps && Int.equal shape.(rank - 1) m)
    then
      invalid_arg
        (Printf.sprintf
           "Recognition.Iilqr.log_prob: u must be [%d; …; %d] (the horizon, any sample \
            axes, the input dimension), got [%s]"
           t_steps
           m
           (shape_string shape));
    let batch_dims = Array.sub shape ~pos:1 ~len:(rank - 2) in
    let batch = Array.fold batch_dims ~init:1 ~f:( * ) in
    let l_time = Covariance.factor time in
    let l_space = Covariance.factor space in
    let u3 = reshape (Array.append [| t_steps |] (Array.append [| batch |] [| m |])) u in
    let diff = Infix.(u3 - reshape [| t_steps; 1; m |] mu) in
    (* [(u − μ)ᵀ Σ⁻¹ (u − μ) = ‖L_time⁻¹ (u − μ) L_space⁻ᵀ‖²_F], two triangular
       solves: one down the time axis, one down the input axis. *)
    let along_time = reshape [| t_steps; batch * m |] diff in
    let solved_time = solve_triangular ~triangle:Upper l_time along_time in
    let rows = reshape [| t_steps * batch; m |] solved_time in
    let solved_space =
      matrix_transpose (solve_triangular ~triangle:Upper l_space (matrix_transpose rows))
    in
    let quadratic =
      reshape
        (Array.append [| t_steps |] batch_dims)
        (sum ~axes:[ -1 ] Infix.(solved_space * solved_space))
      |> sum ~axes:[ 0 ]
    in
    let log_det =
      Infix.(
        (Covariance.log_det time *$ Float.of_int m)
        + (Covariance.log_det space *$ Float.of_int t_steps))
    in
    let dim = Float.of_int (t_steps * m) in
    Infix.((quadratic + (log_det + scalar_at (beside u) dtype (dim *. log_2pi))) *$ -0.5)

  (* [initial_factor init] is the upper factor [U] of the Laplace precision
     [P = UᵀU]. The initial state's covariance is [exp (2 log_scale) · P⁻¹],
     which is [M Mᵀ] with [M = exp log_scale · U⁻¹]. *)
  let initial_factor (type w) (init : (w, 's) initial) =
    cholesky ~triangle:Upper init.precision

  (* [sample_initial init ~log_scale ~n_samples ~key] draws
     [x = mean + exp log_scale · U⁻¹ ξ] with [ξ] standard normal: the draws
     have covariance [exp (2 log_scale) · P⁻¹], reparameterized in the mean and
     in the scale. *)
  let sample_initial
        (type w)
        (init : (w, 's) initial)
        ~(log_scale : (w, 's) value)
        ~n_samples
        ~key
    =
    if n_samples <= 0
    then invalid_arg "Recognition.Iilqr.sample_initial: n_samples must be positive";
    let n = (Nx.shape init.mean).(0) in
    let xi =
      Nx.Rng.normal_at (beside init.mean) ~key (Nx.dtype init.mean) [| n_samples; n |]
    in
    (* [U⁻¹ ξ] row by row: the transpose of the solution of [U X = ξᵀ]. *)
    let upper = initial_factor init in
    let noise =
      matrix_transpose (solve_triangular ~triangle:Upper upper (matrix_transpose xi))
    in
    Infix.(reshape [| 1; n |] init.mean + (noise * exp log_scale))

  (* [log_prob_initial init ~log_scale x] is [log q (x)] for
     [q = N(mean, exp (2 log_scale) · P⁻¹)], summed over the last axis: one
     value per row of [x]. The scale belongs in the precision factor:
     [exp (2 log_scale) · P⁻¹ = (e^{-log_scale} U)⁻ᵀ (e^{-log_scale} U)⁻¹], so
     scaling [U] is the whole of it. *)
  let log_prob_initial
        (type w)
        (init : (w, 's) initial)
        ~(log_scale : (w, 's) value)
        (x : (w, 's) value)
    =
    let factor = Infix.(initial_factor init * exp (log_scale *$ -1.0)) in
    Density.logp ~mean:init.mean ~covariance:(Density.Precision_cholesky { factor }) x

  (* [initial_log_scale params] is the scale of the Kronecker recognition's
     initial-state covariance, the block's only learned parameter there. *)
  let initial_log_scale (type w) (params : ((w, 's) value, 's) params) =
    match params with
    | Kron { initial_log_scale = scale; _ } -> scale
    | Laplace _ ->
      invalid_arg
        "Recognition.Iilqr.initial_log_scale: the Laplace covariance has one scale for \
         every block; read it from the parameters"

  (* [laplace_log_scale params] is that one scale: every block of the local
     model's Gaussian, the initial state's included. *)
  let laplace_log_scale (type w) (params : ((w, 's) value, 's) params) =
    match params with
    | Laplace { log_scale; _ } -> log_scale
    | Kron _ ->
      invalid_arg
        "Recognition.Iilqr.laplace_log_scale: the Kronecker covariance has no Laplace \
         scale"

  let stopped_initial (type w) (init : (w, 's) initial) : (w, 's) initial =
    { mean = Rune.detach init.mean; precision = init.precision }

  (* [stopped params] is the same parameters with every tensor detached. The
     density of [infer] is evaluated at it, so that the gradient of the bound
     reaches the recognition only through the sampled latents: the
     path-derivative (sticking-the-landing) estimator of the KL gradient. *)
  let stopped (type w) (params : ((w, 's) value, 's) params) : ((w, 's) value, 's) params =
    match params with
    | Kron { space; time; initial_log_scale } ->
      Kron
        { space =
            { Covariance.d = Rune.detach space.d; Covariance.t = Rune.detach space.t }
        ; time = { Covariance.d = Rune.detach time.d; Covariance.t = Rune.detach time.t }
        ; initial_log_scale = Rune.detach initial_log_scale
        }
    | Laplace { log_scale; damping } ->
      Laplace { log_scale = Rune.detach log_scale; damping }

  (* [stop_gaussian_mean gaussian] detaches the trajectory mean of [gaussian]
     for the Sticking-the-Landing density in [infer_one]. Its curvature factors
     were already built detached in [local]. *)
  let stop_gaussian_mean (type w) (gaussian : (float, w, 's) Dilqr.Lqr.Laplace.t)
    : (float, w, 's) Dilqr.Lqr.Laplace.t
    =
    let nominal : (float, w, 's) Dilqr.Lqr.solution =
      { xs = Rune.detach gaussian.Dilqr.Lqr.Laplace.nominal.Dilqr.Lqr.xs
      ; us = Rune.detach gaussian.Dilqr.Lqr.Laplace.nominal.Dilqr.Lqr.us
      }
    in
    { gaussian with
      Dilqr.Lqr.Laplace.nominal
    ; initial =
        Option.map
          gaussian.Dilqr.Lqr.Laplace.initial
          ~f:(fun (init : (float, w, 's) Dilqr.Lqr.initial) ->
            { init with Dilqr.Lqr.mean = Rune.detach init.Dilqr.Lqr.mean })
    }

  let infer_from_solved
        (type w d l e)
        (gen : (w, d, l, e, 's) generative)
        ~(params : ((w, 's) value, 's) params)
        ~n_samples
        ~key
        (solved : (w, 's) solved)
    =
    match solved.local with
    | Some (gaussian, tape) ->
      (* The local model's Gaussian. [local] built the curvature factors and
         [tape] detached, and left the solve's trajectory live in [gaussian],
         so the draws differentiate through the mean (via the solve's implicit
         VJP) and through [log_scale], while the density detaches both. *)
      let log_scale = laplace_log_scale params in
      let draws = Dilqr.Lqr.Laplace.sample ~tape gaussian ~log_scale ~key ~n_samples in
      let x0 = slice [ I 0 ] draws.Dilqr.Lqr.xs in
      let u = draws.Dilqr.Lqr.us in
      let log_prob =
        Dilqr.Lqr.Laplace.log_prob
          ~tape
          (stop_gaussian_mean gaussian)
          ~log_scale:(Rune.detach log_scale)
          ~x0
          ~us:u
      in
      { x0; u; log_prob }
    | None ->
      let mu_u = solved.mean_u in
      let init = solved.initial in
      let space, time = kron_factors params in
      let space_s, time_s = kron_factors (stopped params) in
      let log_scale = initial_log_scale params in
      (* One subkey per draw group, so the initial state and the inputs are
         independent draws. *)
      let keys = Nx.Rng.split ~n:2 key in
      let x0 = sample_initial init ~log_scale ~n_samples ~key:keys.(0) in
      let u = sample_u gen ~space ~time ~mu:mu_u ~n_samples ~key:keys.(1) in
      let log_prob =
        Infix.(
          log_prob_u gen ~space:space_s ~time:time_s ~mu:(Rune.detach mu_u) u
          + log_prob_initial (stopped_initial init) ~log_scale:(Rune.detach log_scale) x0)
      in
      { x0; u; log_prob }

  let mean_from_solved (type w d l e) (gen : (w, d, l, e, 's) generative) solved =
    { x0 = reshape [| 1; gen.n |] solved.mean_x0
    ; u = reshape [| gen.n_steps; 1; gen.m |] solved.mean_u
    }

  let log_prob_from_solved
        (type w d l e)
        (gen : (w, d, l, e, 's) generative)
        ~(params : ((w, 's) value, 's) params)
        (solved : (w, 's) solved)
        (samples : (w, 's) samples)
    =
    check_samples
      ~caller:"Recognition.Iilqr.log_prob"
      ~n_steps:gen.n_steps
      ~n:gen.n
      ~m:gen.m
      samples;
    match solved.local with
    | Some (gaussian, tape) ->
      (* The mean and the scale are live here: this is the diagnostic entry
         point, where a caller may want the density's own derivative. *)
      Dilqr.Lqr.Laplace.log_prob
        ~tape
        gaussian
        ~log_scale:(laplace_log_scale params)
        ~x0:samples.x0
        ~us:samples.u
    | None ->
      let mu_u = solved.mean_u in
      let space, time = kron_factors params in
      let log_prob_u' = log_prob_u gen ~space ~time ~mu:mu_u samples.u in
      Infix.(
        log_prob_u'
        + log_prob_initial solved.initial ~log_scale:(initial_log_scale params) samples.x0)

  (* One iLQR solve per trial. Observation potentials are precomputed once
     across the whole mini-batch before the per-trial map; [Rune.vmap] then
     maps a fixed solve over the flattened trial batch, and its implicit VJP is
     batched by the same map, so a mini-batch differentiates in one pass. The
     adaptive solve reads scalars on the host, so it runs one trial at a
     time. *)
  let infer
        (type w d l e)
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~params
        ?solve
        ~n_samples
        ~key
        data
    =
    let dims = data_batch_dims ~n_steps:gen.n_steps ~n_output:gen.n_output data in
    let at = beside data in
    let (Likelihood.Prepared.T prep) = Likelihood.prepared gen.likelihood in
    if Array.is_empty dims
    then (
      let sh, tp, tc = prepare_observations prep gp.likelihood data in
      let solved = solve_prepared gen gp prep ~sh ~tp ~tc ~params ?solve ~at () in
      infer_from_solved gen ~params ~n_samples ~key solved)
    else (
      let batch = batch_size dims in
      let flat_data = reshape [| batch; gen.n_steps; gen.n_output |] data in
      let sh, tp, tc = prepare_observations prep gp.likelihood flat_data in
      match Option.value solve ~default with
      | Adaptive _ ->
        (* The adaptive solve reads scalars on the host, so it cannot run
           inside [Rune.vmap]; solve the trials one by one instead. *)
        let keys = Nx.Rng.split ~n:batch key in
        let ps =
          Array.init batch ~f:(fun i ->
            let tp_i = slice_trial prep.trial_param i tp in
            let tc_i = slice_trial prep.trial_const i tc in
            let solved =
              solve_prepared gen gp prep ~sh ~tp:tp_i ~tc:tc_i ~params ?solve ~at ()
            in
            infer_from_solved gen ~params ~n_samples ~key:keys.(i) solved)
        in
        stack_posterior ~dims ~n_samples ~n:gen.n ~n_steps:gen.n_steps ~m:gen.m ps
      | Fixed _ ->
        let keys = Nx.Rng.split_batch ~n:batch key in
        let trial_ptree = Nx.Ptree.pair prep.trial_param prep.trial_const in
        let p =
          posterior_of_pair
            (Rune.vmap
               Nx.Ptree.(
                 pair trial_ptree Nx.Rng.ptree @-> returns (posterior_structure ()))
               (fun ((tp_i, tc_i), key) ->
                  let solved =
                    solve_prepared gen gp prep ~sh ~tp:tp_i ~tc:tc_i ~params ?solve ~at ()
                  in
                  posterior_to_pair (infer_from_solved gen ~params ~n_samples ~key solved))
               ((tp, tc), keys))
        in
        { x0 = unflat_x0 ~dims ~n_samples ~n:gen.n p.x0
        ; u = unflat_u ~dims ~n_steps:gen.n_steps ~n_samples ~m:gen.m p.u
        ; log_prob = unflat_log_prob ~dims ~n_samples p.log_prob
        })

  let mean
        (type w d l e)
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~params
        ?solve
        data
    =
    let dims = data_batch_dims ~n_steps:gen.n_steps ~n_output:gen.n_output data in
    let at = beside data in
    let (Likelihood.Prepared.T prep) = Likelihood.prepared gen.likelihood in
    if Array.is_empty dims
    then (
      let sh, tp, tc = prepare_observations prep gp.likelihood data in
      mean_from_solved gen (solve_prepared gen gp prep ~sh ~tp ~tc ~params ?solve ~at ()))
    else (
      let batch = batch_size dims in
      let flat_data = reshape [| batch; gen.n_steps; gen.n_output |] data in
      let sh, tp, tc = prepare_observations prep gp.likelihood flat_data in
      match Option.value solve ~default with
      | Adaptive _ ->
        let ss =
          Array.init batch ~f:(fun i ->
            let tp_i = slice_trial prep.trial_param i tp in
            let tc_i = slice_trial prep.trial_const i tc in
            let solved =
              solve_prepared gen gp prep ~sh ~tp:tp_i ~tc:tc_i ~params ?solve ~at ()
            in
            mean_from_solved gen solved)
        in
        stack_samples ~dims ~n_samples:1 ~n:gen.n ~n_steps:gen.n_steps ~m:gen.m ss
      | Fixed _ ->
        let trial_ptree = Nx.Ptree.pair prep.trial_param prep.trial_const in
        let p =
          samples_of_pair
            (Rune.vmap
               Nx.Ptree.(trial_ptree @-> returns (samples_structure ()))
               (fun (tp_i, tc_i) ->
                  let solved =
                    solve_prepared gen gp prep ~sh ~tp:tp_i ~tc:tc_i ~params ?solve ~at ()
                  in
                  samples_to_pair (mean_from_solved gen solved))
               (tp, tc))
        in
        { x0 = unflat_x0 ~dims ~n_samples:1 ~n:gen.n p.x0
        ; u = unflat_u ~dims ~n_steps:gen.n_steps ~n_samples:1 ~m:gen.m p.u
        })

  let log_prob
        (type w d l e)
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~params
        ?solve
        data
        (samples : (w, 's) samples)
    =
    let dims = data_batch_dims ~n_steps:gen.n_steps ~n_output:gen.n_output data in
    let at = beside data in
    let (Likelihood.Prepared.T prep) = Likelihood.prepared gen.likelihood in
    if Array.is_empty dims
    then (
      let sh, tp, tc = prepare_observations prep gp.likelihood data in
      let solved = solve_prepared gen gp prep ~sh ~tp ~tc ~params ?solve ~at () in
      log_prob_from_solved gen ~params solved samples)
    else (
      let batch = batch_size dims in
      let batch_rank = Array.length dims in
      let x0_shape = Nx.shape samples.x0 in
      if Array.length x0_shape <> batch_rank + 2
      then
        invalid_arg
          (Printf.sprintf
             "Recognition.Iilqr.log_prob: x0 must be [batch…; n_samples; %d], got [%s]"
             gen.n
             (shape_string x0_shape));
      let n_samples = x0_shape.(batch_rank) in
      let flat_data = reshape [| batch; gen.n_steps; gen.n_output |] data in
      let sh, tp, tc = prepare_observations prep gp.likelihood flat_data in
      let x0 = flat_x0 ~dims ~n_samples ~n:gen.n samples.x0 in
      let u = flat_u ~dims ~n_steps:gen.n_steps ~n_samples ~m:gen.m samples.u in
      let log_prob =
        match Option.value solve ~default with
        | Adaptive _ ->
          (* [Rune.vmap] cannot hold the adaptive solve's host-side reads. *)
          stack
            ~axis:0
            (Array.to_list
               (Array.init batch ~f:(fun i ->
                  let tp_i = slice_trial prep.trial_param i tp in
                  let tc_i = slice_trial prep.trial_const i tc in
                  let solved =
                    solve_prepared gen gp prep ~sh ~tp:tp_i ~tc:tc_i ~params ?solve ~at ()
                  in
                  log_prob_from_solved
                    gen
                    ~params
                    solved
                    { x0 = slice [ I i ] x0; u = slice [ I i ] u })))
        | Fixed _ ->
          let trial_ptree = Nx.Ptree.pair prep.trial_param prep.trial_const in
          Rune.vmap
            Nx.Ptree.(pair trial_ptree (pair tensor tensor) @-> returns tensor)
            (fun ((tp_i, tc_i), (x0, u)) ->
               let solved =
                 solve_prepared gen gp prep ~sh ~tp:tp_i ~tc:tc_i ~params ?solve ~at ()
               in
               log_prob_from_solved gen ~params solved { x0; u })
            ((tp, tc), (x0, u))
      in
      unflat_log_prob ~dims ~n_samples log_prob)

  (** [make ~at ?covariance ~n ~m ~n_steps ~n_output ()] is the
      iLQR recognition. [covariance] (default [kron ()]) selects what [q]'s
      covariance is, and with it everything that covariance starts from. The
      dimensions are the model's; {!Model.make} checks them against the other
      components and takes the horizon from here. *)
  let make ~at ?(covariance = kron ()) ~n ~m ~n_steps ~n_output () =
    if n <= 0 then invalid_arg "Recognition.Iilqr.make: n must be positive";
    if m <= 0 then invalid_arg "Recognition.Iilqr.make: m must be positive";
    if n_steps <= 0 then invalid_arg "Recognition.Iilqr.make: n_steps must be positive";
    if n_output <= 0 then invalid_arg "Recognition.Iilqr.make: n_output must be positive";
    let init (type w) ?key:(_ : 's Nx.Rng.key option) (dtype : (float, w) Nx.dtype) =
      match covariance with
      | Kron { sigma2_time; sigma2_space } ->
        Kron
          { space = Covariance.make ~at ~sigma2:sigma2_space ~n:m dtype
          ; time = Covariance.make ~at ~sigma2:sigma2_time ~n:n_steps dtype
          ; initial_log_scale = scalar_at at dtype 0.0
          }
      | Laplace { damping } ->
        (* One scalar for every block, the initial state's included. *)
        Laplace { log_scale = scalar_at at dtype 0.0; damping }
    in
    make
      ~dims:{ n; m; n_steps; n_output }
      ~infers_inputs:true
      ~name:
        (match covariance with
         | Kron _ -> "ilqr"
         | Laplace _ -> "ilqr_laplace")
      ~structure:(structure ())
      ~init
      ~infer
      ~mean
      ~log_prob
      ()

  let place ~at p =
    Nx.Ptree.place
      (module struct
        type ('a, 's) t = ('a, 's) params

        let walk = walk_params
      end)
      at
      p
end

(* {1 LFADS recognition} *)

(** The LFADS recognition (Pandarinath et al., 2018): the initial state is
    inferred by two bidirectional encoders and the inputs are produced by a
    controller RNN that runs alongside the generator.

    The architecture is the paper's, with the primitive recurrent cell of
    this library ({!Dynamics.Mgu}) wherever the paper has an RNN, and the
    generative model of this library ({!Model.dynamics}, {!Model.likelihood}
    and {!Model.prior}) in place of LFADS's own generator, factors and rate
    model:

    - {b Initial condition.} Two encoder RNNs read the observations, one in
      time order and one in reverse. Their final states are concatenated and
      an affine readout gives the mean and log-variance of a diagonal
      Gaussian over the initial state [x_0]. The prior is the model's
      {!Initial} prior.
    - {b Controller.} A second pair of encoder RNNs reads the observations
      bidirectionally and produces a feature at every step. A controller RNN
      runs forward in time over the concatenation of that feature with the
      previous generator state; an affine readout of its state gives the
      mean and log-variance of a diagonal Gaussian over the input [u_t].
    - {b Joint posterior.} [q(x_0, u_{0:T-1}) = q(x_0) · Π_t q(u_t | u_{<t}, x_{<t}, o)], an autoregressive Gaussian whose [u_t] factor conditions
      on the generator state reached by the inputs before it — the paper's
      dependence on the previous factor, written through the generator state
      because in this library the generator is the model's dynamics. A
      feedback through a linear factor readout [W_fac g] would only compose
      with the controller's own input weights, so the state is fed directly.

    {b The paper's variants.} [~with_inputs:false] drops the controller and
    its encoders from the posterior (they still exist, unused): the inputs
    are then the point mass at zero and only the initial state is inferred,
    which is the original LFADS model without inferred inputs. [~n_ic],
    [~n_ci] and [~n_ctrl] are the state sizes of the two encoder pairs and
    the controller.

    {b Initialization.} The encoder cells start from learned initial states,
    as the paper's references do, and the input readout is initialized small
    so that the posterior starts close to the model's input prior. *)
module Lfads = struct
  type ('a, 's) params =
    { ic_fwd : ('a, 's) Dynamics.Mgu.params (** initial-condition encoder, forward *)
    ; ic_bwd : ('a, 's) Dynamics.Mgu.params (** initial-condition encoder, backward *)
    ; ci_fwd : ('a, 's) Dynamics.Mgu.params (** controller-input encoder, forward *)
    ; ci_bwd : ('a, 's) Dynamics.Mgu.params (** controller-input encoder, backward *)
    ; con : ('a, 's) Dynamics.Mgu.params (** controller RNN *)
    ; ic_fwd_init : 'a (** [[n_ic]]; learned initial state *)
    ; ic_bwd_init : 'a (** [[n_ic]] *)
    ; ci_fwd_init : 'a (** [[n_ci]] *)
    ; ci_bwd_init : 'a (** [[n_ci]] *)
    ; con_init : 'a (** [[n_ctrl]] *)
    ; ic_readout : 'a (** [[2 n_ic; 2 n]]; the mean and log-variance of [x_0] *)
    ; ic_readout_bias : 'a (** [[2 n]] *)
    ; u_readout : 'a (** [[n_ctrl; 2 m]]; the mean and log-variance of [u_t] *)
    ; u_readout_bias : 'a (** [[2 m]] *)
    }
  [@@deriving ptree]

  let structure () =
    Nx.Ptree.instantiate
      (module struct
        type ('a, 's) t = ('a, 's) params

        let walk = walk_params
      end)

  (* [run_mgu ~phi p ~init inputs] folds the cell over the leading (time)
     axis of [inputs] from the learned [init] state and returns every state,
     of shape [T; n_state]. *)
  let run_mgu
        ~phi
        (p : (('w, 's) value, 's) Dynamics.Mgu.params)
        ~(init : ('w, 's) value)
        inputs
    =
    let t_steps = (Nx.shape inputs).(0) in
    let ks = arange_at (beside inputs) (Nx.dtype inputs) 0 t_steps 1 in
    let _, ys =
      Rune.scan
        Nx.Ptree.tensor
        Nx.Ptree.(pair tensor tensor)
        Nx.Ptree.tensor
        (fun x (u, k) ->
           let x' = Dynamics.Mgu.dyn ~phi p ~k ~x ~u in
           x', x')
        ~init
        (inputs, ks)
    in
    ys

  (* [encode_ic ~phi p data] is the concatenation of the two
     initial-condition encoders' final states, of shape [[2 n_ic]]. The
     backward encoder reads the reversed data. *)
  let encode_ic ~phi (p : (('w, 's) value, 's) params) data =
    let t_steps = (Nx.shape data).(0) in
    let data_rev = flip ~axes:[ 0 ] data in
    let ic_fwd = run_mgu ~phi p.ic_fwd ~init:p.ic_fwd_init data in
    let ic_bwd = run_mgu ~phi p.ic_bwd ~init:p.ic_bwd_init data_rev in
    concatenate ~axis:0 [ get [ t_steps - 1 ] ic_fwd; get [ t_steps - 1 ] ic_bwd ]

  (* [encode_con ~phi p data] holds, at row [t], the concatenation of the
     controller-input encoders' states at time [t], of shape [[T; 2 n_ci]].
     The backward encoder's outputs are flipped back to time order. *)
  let encode_con ~phi (p : (('w, 's) value, 's) params) data =
    let data_rev = flip ~axes:[ 0 ] data in
    let ci_fwd = run_mgu ~phi p.ci_fwd ~init:p.ci_fwd_init data in
    let ci_bwd = flip ~axes:[ 0 ] (run_mgu ~phi p.ci_bwd ~init:p.ci_bwd_init data_rev) in
    concatenate ~axis:1 [ ci_fwd; ci_bwd ]

  (* [ic_posterior p e_ic] is the mean and log-variance of [x_0], of shape
     [[n]] each. *)
  let ic_posterior (p : (('w, 's) value, 's) params) e_ic =
    split2 ~axis:0 Infix.((e_ic *@ p.ic_readout) + p.ic_readout_bias)

  (* [rollout ~phi gen gp p ~e_con ~x0 ~eps] runs the controller and the
     generator forward in time over a batch of [n_samples] trajectories:
     [x0] is [[n_samples; n]], [eps] is [[n_steps; n_samples; m]] and holds
     the standard normal draw of every step. It returns the sampled inputs
     [[n_steps; n_samples; m]] and the per-step means and log-variances of
     their Gaussian conditionals, both of the same shape. *)
  let rollout
        (type w d l e)
        ~phi
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        (p : ((w, 's) value, 's) params)
        ~e_con
        ~x0
        ~eps
    =
    let n_samples = (Nx.shape x0).(0) in
    let n_ctrl = Array.get (Nx.shape p.con_init) 0 in
    let t_steps = gen.n_steps in
    let ks = arange_at (beside e_con) gen.dtype 0 t_steps 1 in
    let c0 = broadcast_to [| n_samples; n_ctrl |] p.con_init in
    let step (g, c) ((e_con_t, eps_t), k) =
      let e = broadcast_to [| n_samples; (Nx.shape e_con_t).(0) |] e_con_t in
      let inp = concatenate ~axis:1 [ e; g ] in
      let c' = Dynamics.Mgu.dyn ~phi p.con ~k ~x:c ~u:inp in
      let mu, logvar = split2 ~axis:1 Infix.((c' *@ p.u_readout) + p.u_readout_bias) in
      let u = Infix.(mu + (eps_t * exp (logvar *$ 0.5))) in
      let g' = Dynamics.dyn gen.dynamics gp.dynamics ~k ~x:g ~u in
      (g', c'), (u, (mu, logvar))
    in
    let _, (us, (mus, logvars)) =
      Rune.scan
        Nx.Ptree.(pair tensor tensor)
        Nx.Ptree.(pair (pair tensor tensor) tensor)
        Nx.Ptree.(pair tensor (pair tensor tensor))
        step
        ~init:(x0, c0)
        ((e_con, eps), ks)
    in
    us, mus, logvars

  (* [replay ~phi gen gp p ~e_con ~x0 ~u] recomputes the controller
     conditionals along a given trajectory and returns [log q(u | x0)], of
     shape [[n_samples]]. The controller reads the generator state reached
     by the given inputs, so the replay is exact — the chain rule needs the
     conditionals at the values they conditioned on, nothing else. *)
  let replay
        (type w d l e)
        ~phi
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        (p : ((w, 's) value, 's) params)
        ~e_con
        ~x0
        ~u
    =
    let n_samples = (Nx.shape x0).(0) in
    let n_ctrl = Array.get (Nx.shape p.con_init) 0 in
    let t_steps = gen.n_steps in
    let ks = arange_at (beside e_con) gen.dtype 0 t_steps 1 in
    let c0 = broadcast_to [| n_samples; n_ctrl |] p.con_init in
    let step (g, c) ((e_con_t, u_t), k) =
      let e = broadcast_to [| n_samples; (Nx.shape e_con_t).(0) |] e_con_t in
      let inp = concatenate ~axis:1 [ e; g ] in
      let c' = Dynamics.Mgu.dyn ~phi p.con ~k ~x:c ~u:inp in
      let mu, logvar = split2 ~axis:1 Infix.((c' *@ p.u_readout) + p.u_readout_bias) in
      let lp = diagonal_logp ~mean:mu ~log_variances:logvar u_t in
      let g' = Dynamics.dyn gen.dynamics gp.dynamics ~k ~x:g ~u:u_t in
      (g', c'), lp
    in
    let _, lps =
      Rune.scan
        Nx.Ptree.(pair tensor tensor)
        Nx.Ptree.(pair (pair tensor tensor) tensor)
        Nx.Ptree.tensor
        step
        ~init:(x0, c0)
        ((e_con, u), ks)
    in
    sum ~axes:[ 0 ] lps

  let infer_one
        (type w d l e)
        ~phi
        ~with_inputs
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~params
        ?solve:_
        ~n_samples
        ~key
        data
    =
    check_data ~n_steps:gen.n_steps ~n_output:gen.n_output data;
    if n_samples <= 0 then invalid_arg "Recognition.Lfads: n_samples must be positive";
    let e_ic = encode_ic ~phi params data in
    let ic_mean, ic_logvar = ic_posterior params e_ic in
    let ic_mean = reshape [| 1; gen.n |] ic_mean
    and ic_logvar = reshape [| 1; gen.n |] ic_logvar in
    let keys = Nx.Rng.split ~n:2 key in
    let eps_ic =
      Nx.Rng.normal_at (beside ic_mean) ~key:keys.(0) gen.dtype [| n_samples; gen.n |]
    in
    let x0 = Infix.(ic_mean + (eps_ic * exp (ic_logvar *$ 0.5))) in
    (* The densities are evaluated with the Gaussian means and log-variances
       detached, so that the gradient of the bound reaches the encoder and
       controller only through the sampled latents: the path-derivative
       (sticking-the-landing) estimator of the KL gradient. The values are
       the exact log densities. *)
    let ic_logp =
      diagonal_logp ~mean:(Rune.detach ic_mean) ~log_variances:(Rune.detach ic_logvar) x0
    in
    if not with_inputs
    then
      { x0
      ; u = zeros_at (beside x0) gen.dtype [| gen.n_steps; n_samples; gen.m |]
      ; log_prob = ic_logp
      }
    else (
      let e_con = encode_con ~phi params data in
      let eps =
        Nx.Rng.normal_at
          (beside ic_mean)
          ~key:keys.(1)
          gen.dtype
          [| gen.n_steps; n_samples; gen.m |]
      in
      let u, mus, logvars = rollout ~phi gen gp params ~e_con ~x0 ~eps in
      let u_logp =
        sum
          ~axes:[ 0 ]
          (diagonal_logp ~mean:(Rune.detach mus) ~log_variances:(Rune.detach logvars) u)
      in
      { x0; u; log_prob = Infix.(ic_logp + u_logp) })

  let mean_one
        (type w d l e)
        ~phi
        ~with_inputs
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~params
        ?solve:_
        data
    =
    check_data ~n_steps:gen.n_steps ~n_output:gen.n_output data;
    let e_ic = encode_ic ~phi params data in
    let ic_mean, _ = ic_posterior params e_ic in
    let x0 = reshape [| 1; gen.n |] ic_mean in
    if not with_inputs
    then { x0; u = zeros_at (beside x0) gen.dtype [| gen.n_steps; 1; gen.m |] }
    else (
      let e_con = encode_con ~phi params data in
      let eps = zeros_at (beside x0) gen.dtype [| gen.n_steps; 1; gen.m |] in
      let u, _, _ = rollout ~phi gen gp params ~e_con ~x0 ~eps in
      { x0; u })

  let log_prob_one
        (type w d l e)
        ~phi
        ~with_inputs
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~params
        ?solve:_
        data
        (samples : (w, 's) samples)
    =
    check_data ~n_steps:gen.n_steps ~n_output:gen.n_output data;
    check_samples
      ~caller:"Recognition.Lfads.log_prob"
      ~n_steps:gen.n_steps
      ~n:gen.n
      ~m:gen.m
      samples;
    let e_ic = encode_ic ~phi params data in
    let ic_mean, ic_logvar = ic_posterior params e_ic in
    let ic_logp =
      diagonal_logp
        ~mean:(reshape [| 1; gen.n |] ic_mean)
        ~log_variances:(reshape [| 1; gen.n |] ic_logvar)
        samples.x0
    in
    if not with_inputs
    then ic_logp
    else (
      let e_con = encode_con ~phi params data in
      Infix.(ic_logp + replay ~phi gen gp params ~e_con ~x0:samples.x0 ~u:samples.u))

  (* The same trial-level map as the iLQR recognition: the encoder reads one
     trial and [Rune.vmap] stacks the trials' draws. *)
  let infer
        (type w d l e)
        ~phi
        ~with_inputs
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~params
        ?solve:_
        ~n_samples
        ~key
        data
    =
    let dims = data_batch_dims ~n_steps:gen.n_steps ~n_output:gen.n_output data in
    if Array.is_empty dims
    then infer_one ~phi ~with_inputs gen gp ~params ~n_samples ~key data
    else (
      let batch = batch_size dims in
      let flat_data = reshape [| batch; gen.n_steps; gen.n_output |] data in
      let keys = Nx.Rng.split_batch ~n:batch key in
      let p =
        posterior_of_pair
          (Rune.vmap
             Nx.Ptree.(pair tensor Nx.Rng.ptree @-> returns (posterior_structure ()))
             (fun (data, key) ->
                posterior_to_pair
                  (infer_one ~phi ~with_inputs gen gp ~params ~n_samples ~key data))
             (flat_data, keys))
      in
      { x0 = unflat_x0 ~dims ~n_samples ~n:gen.n p.x0
      ; u = unflat_u ~dims ~n_steps:gen.n_steps ~n_samples ~m:gen.m p.u
      ; log_prob = unflat_log_prob ~dims ~n_samples p.log_prob
      })

  let mean
        (type w d l e)
        ~phi
        ~with_inputs
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~params
        ?solve:_
        data
    =
    let dims = data_batch_dims ~n_steps:gen.n_steps ~n_output:gen.n_output data in
    if Array.is_empty dims
    then mean_one ~phi ~with_inputs gen gp ~params data
    else (
      let batch = batch_size dims in
      let flat_data = reshape [| batch; gen.n_steps; gen.n_output |] data in
      let p =
        samples_of_pair
          (Rune.vmap
             Nx.Ptree.(tensor @-> returns (samples_structure ()))
             (fun data ->
                samples_to_pair (mean_one ~phi ~with_inputs gen gp ~params data))
             flat_data)
      in
      { x0 = unflat_x0 ~dims ~n_samples:1 ~n:gen.n p.x0
      ; u = unflat_u ~dims ~n_steps:gen.n_steps ~n_samples:1 ~m:gen.m p.u
      })

  let log_prob
        (type w d l e)
        ~phi
        ~with_inputs
        (gen : (w, d, l, e, 's) generative)
        (gp : (w, d, l, e, 's) gparams)
        ~params
        ?solve:_
        data
        (samples : (w, 's) samples)
    =
    let dims = data_batch_dims ~n_steps:gen.n_steps ~n_output:gen.n_output data in
    if Array.is_empty dims
    then log_prob_one ~phi ~with_inputs gen gp ~params data samples
    else (
      let batch = batch_size dims in
      let batch_rank = Array.length dims in
      let x0_shape = Nx.shape samples.x0 in
      if Array.length x0_shape <> batch_rank + 2
      then
        invalid_arg
          (Printf.sprintf
             "Recognition.Lfads.log_prob: x0 must be [batch…; n_samples; %d], got [%s]"
             gen.n
             (shape_string x0_shape));
      let n_samples = x0_shape.(batch_rank) in
      let flat_data = reshape [| batch; gen.n_steps; gen.n_output |] data in
      let x0 = flat_x0 ~dims ~n_samples ~n:gen.n samples.x0 in
      let u = flat_u ~dims ~n_steps:gen.n_steps ~n_samples ~m:gen.m samples.u in
      let log_prob =
        Rune.vmap
          Nx.Ptree.(pair tensor (pair tensor tensor) @-> returns tensor)
          (fun (data, (x0, u)) ->
             log_prob_one ~phi ~with_inputs gen gp ~params data { x0; u })
          (flat_data, (x0, u))
      in
      unflat_log_prob ~dims ~n_samples log_prob)

  (** [make ?n_ic ?n_ci ?n_ctrl ?with_inputs ?phi ?key ~n ~m ~n_steps ~n_output dtype] is the LFADS recognition. [n_ic] (default [64]) and
      [n_ci] (default [n_ic]) are the encoder state sizes, [n_ctrl] (default
      [32]) the controller's. [with_inputs] (default [true]) selects whether
      the controller infers inputs at all. [phi] (default {!Nx.tanh}) is the
      activation of every {!Dynamics.Mgu} cell. [key] seeds the initialization
      and defaults to the current random scope. *)
  let make
        (type w)
        ~at
        ?(n_ic = 64)
        ?n_ci
        ?(n_ctrl = 32)
        ?(with_inputs = true)
        ?(phi = tanh)
        ~n
        ~m
        ~n_steps
        ~n_output
        ()
    =
    let n_ci = Option.value n_ci ~default:n_ic in
    if n_ic <= 0 then invalid_arg "Recognition.Lfads.make: n_ic must be positive";
    if n_ci <= 0 then invalid_arg "Recognition.Lfads.make: n_ci must be positive";
    if n_ctrl <= 0 then invalid_arg "Recognition.Lfads.make: n_ctrl must be positive";
    if n <= 0 then invalid_arg "Recognition.Lfads.make: n must be positive";
    if m <= 0 then invalid_arg "Recognition.Lfads.make: m must be positive";
    if n_steps <= 0 then invalid_arg "Recognition.Lfads.make: n_steps must be positive";
    if n_output <= 0 then invalid_arg "Recognition.Lfads.make: n_output must be positive";
    let init ?key (dtype : (float, w) Nx.dtype) =
      let keys = Option.map key ~f:(fun key -> Nx.Rng.split ~n:7 key) in
      let sub i = Option.map keys ~f:(fun keys -> keys.(i)) in
      let cell key ~n ~m =
        Dynamics.init ?key dtype (Dynamics.Mgu.make ~at ~n ~m ~phi ())
      in
      { ic_fwd = cell (sub 0) ~n:n_ic ~m:n_output
      ; ic_bwd = cell (sub 1) ~n:n_ic ~m:n_output
      ; ci_fwd = cell (sub 2) ~n:n_ci ~m:n_output
      ; ci_bwd = cell (sub 3) ~n:n_ci ~m:n_output
      ; con = cell (sub 4) ~n:n_ctrl ~m:((2 * n_ci) + n)
      ; ic_fwd_init = zeros_at at dtype [| n_ic |]
      ; ic_bwd_init = zeros_at at dtype [| n_ic |]
      ; ci_fwd_init = zeros_at at dtype [| n_ci |]
      ; ci_bwd_init = zeros_at at dtype [| n_ci |]
      ; con_init = zeros_at at dtype [| n_ctrl |]
      ; ic_readout =
          scaled_randn
            ~at
            ?key:(sub 5)
            ~sigma:(1.0 /. Float.sqrt (Float.of_int (2 * n_ic)))
            dtype
            [| 2 * n_ic; 2 * n |]
      ; ic_readout_bias = zeros_at at dtype [| 2 * n |]
      ; u_readout =
          scaled_randn
            ~at
            ?key:(sub 6)
            ~sigma:(1e-2 /. Float.sqrt (Float.of_int n_ctrl))
            dtype
            [| n_ctrl; 2 * m |]
      ; u_readout_bias = zeros_at at dtype [| 2 * m |]
      }
    in
    make
      ~dims:{ n; m; n_steps; n_output }
      ~infers_inputs:with_inputs
      ~name:(if with_inputs then "lfads" else "lfads_initial_condition")
      ~structure:(structure ())
      ~init
      ~infer:(infer ~phi ~with_inputs)
      ~mean:(mean ~phi ~with_inputs)
      ~log_prob:(log_prob ~phi ~with_inputs)
      ()

  let place ~at p =
    Nx.Ptree.place
      (module struct
        type ('a, 's) t = ('a, 's) params

        let walk = walk_params
      end)
      at
      p
end
