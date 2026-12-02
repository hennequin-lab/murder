(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Dilqr authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The linear-quadratic core: one LQR problem as data, its solve, the Riccati
    factors the solve and every derivative of it share, the two implicit
    derivatives, and the rollouts.

    {b The problem.} A {!tape} is the quadratic problem the iLQR iteration
    solves at one linearization, written in deviation form: with
    [τ = (x, u)] the deviation of the state and control from the nominal
    trajectory, minimize

    {[
      Σ_{k<K} (½ τ_kᵀ C_k τ_k + l_τ,k ᵀ τ_k) + ½ x_Kᵀ φ_xx x_K + φ_x ᵀ x_K
      s.t.  x_{k+1} = A_k x_k + B_k u_k,  x_0 = x₀
    ]}

    [C_k] is the loss Hessian ([lxx], [luu], [lux]), [l_τ] the loss gradient
    ([lx], [lu]), and [φ_x], [φ_xx] the terminal gradient and Hessian. The
    constraint carries no constant term: the deviation dynamics of a rollout
    is linear, so the affine part of the local model is already absorbed by
    {!lin}.

    {b The derivative.} {!val-solve} solves that problem by a Riccati backward pass
    and a gain rollout. {!solve_jvp} is its derivative in forward mode,
    {!backward_common} and {!backward_lin} the two halves of the backward pass
    the derivative reuses.

    The derivative is {e implicit}: it is the derivative of the map
    [data ↦ argmin] of the quadratic problem above, not of any iteration that
    finds the argmin. Two ingredients make it cheap:

    - the factorization of the regularized [Q_uu] and the feedback gain [K]
      do not depend on the linear terms, so they are computed once
      ({!backward_common}) and reused by the primal solve and by every
      tangent ({!backward_lin}, {!solve_jvp});
    - no tangent of the quadratic blocks ([lxx], [luu], [lux], [φ_xx]) is
      ever needed: the tangent of [l_τ] and [φ_x] and the tangent of the
      dynamics' constant term carry the whole dependence on the problem's
      parameters.

    {b Batches.} Every per-step tensor may carry leading batch axes between
    the horizon and the dimensions ([horizon; batch...; n]), and every
    function reduces over the horizon and dimension axes only, so matrix
    products broadcast over the batch: these functions are batch-correct as
    they stand. A {e tangent} axis is just such a batch axis, which is what
    lets one call serve a whole batch of tangents ([horizon; k; n; n], say).
    Under [Rune.vmap] the map's lane axis is invisible, so the code reads as
    unbatched code either way. *)

(** The per-step blocks of one linearization, with the horizon as their
    leading axis. Construct one with [Nx.Ptree.instantiate (module Rows)] and
    let a [Rune.vmap] over the horizon fill it in; that is how
    [Dilqr.Solver.blocks] builds a tape, and how a caller assembles a problem
    of their own. *)
module Rows : sig
  type ('a, _) t =
    { a : 'a (** ∂f_k/∂x, shape [horizon; n; n] *)
    ; b : 'a (** ∂f_k/∂u, shape [horizon; n; m] *)
    ; lx : 'a (** ∂l_k/∂x, shape [horizon; n] *)
    ; lu : 'a (** ∂l_k/∂u, shape [horizon; m] *)
    ; lxx : 'a (** ∂²l_k/∂x², shape [horizon; n; n] *)
    ; luu : 'a (** ∂²l_k/∂u², shape [horizon; m; m] *)
    ; lux : 'a (** ∂²l_k/∂u∂x, shape [horizon; m; n] *)
    }

  (** [walk c rows] is the structure of [rows], for [Rune.vmap], [Rune.scan]
      and [Nx.Ptree.map]. Exposed because [Nx.Ptree.instantiate (module Rows)]
      is how a tape is built and traversed. *)
  val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> ('a, 'd) t -> ('b, 'e) t
end

(** The quadratic problem the iLQR iteration solves at one linearization. *)
type ('a, 'b, 'd) tape =
  { blocks : (('a, 'b, 'd) Nx.t, 'd) Rows.t
  ; fx : ('a, 'b, 'd) Nx.t (** ∂φ/∂x at the final state, shape [n] *)
  ; fxx : ('a, 'b, 'd) Nx.t (** ∂²φ/∂x² at the final state, shape [n; n] *)
  }

(** A control law: [u_k = k_k + K_k x_k]. *)
type ('a, 'b, 'd) gains =
  { feedback : ('a, 'b, 'd) Nx.t (** K_k, shape [horizon; m; n] *)
  ; feedforward : ('a, 'b, 'd) Nx.t (** k_k, shape [horizon; m] *)
  }

(** The linear cost terms of a Riccati pass. The primal pass uses the tape's
    own gradients ({!lin_of_tape}); the adjoint pass substitutes cotangent
    slices. *)
type ('a, 'b, 'd) lin =
  { rlx : ('a, 'b, 'd) Nx.t (** [horizon; n] *)
  ; rlu : ('a, 'b, 'd) Nx.t (** [horizon; m] *)
  ; rfx : ('a, 'b, 'd) Nx.t (** [n] *)
  }

(** [lin_of_tape tape] is the tape's own linear terms: the loss gradients and
    the terminal gradient. *)
val lin_of_tape : (float, 'b, 'd) tape -> (float, 'b, 'd) lin

(** [matvec m v] is [m @ v] over every leading axis: a matrix broadcast against
    a batch of vectors. [Nx.matmul] would contract a batched vector's batch
    axis with the matrix, so the vector is promoted to a column and squeezed
    back. Every product with a value gradient here goes through it. *)
val matvec : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t

(** [sym x] is the symmetric part of [x]: [(x + xᵀ) / 2]. Riccati value
    Hessians are symmetric, so a computed one is symmetrized; a cotangent on
    a symmetric block is symmetrized for the same reason. *)
val sym : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t

(** The per-step factors that the primal and every tangent of one LQR solve
    share, and the value function the pass leaves at the horizon's start.
    Build one with {!backward_common}.

    It holds the upper Cholesky factor of the regularized [Q_uu], the feedback
    gain [K = -Q_uu⁻¹ Q_ux], both with the horizon leading, and the value
    Hessian at step 0. The first two are all a tangent needs: the factor to
    solve for its feedforward gain, and [K] to roll a tangent state into a
    tangent control. Nothing here depends on the linear terms of the problem,
    so one copy serves a whole batch of directions, at
    [horizon · (m² + m·n) + n²] — against the [O (horizon · n²)] tape it is
    built from. {!costate}, the only other quantity a tangent batch shares, is
    computed separately and just as cheaply. *)
type ('a, 'b, 'd) common =
  { quu_chol : ('a, 'b, 'd) Nx.t
    (** the upper Cholesky factor of [Q_uu^μ], [horizon; m; m] *)
  ; feedback : ('a, 'b, 'd) Nx.t (** K_k = -Q_uu⁻¹ Q_ux, [horizon; m; n] *)
  ; value_hessian : ('a, 'b, 'd) Nx.t
    (** [V_0 = ∂²/∂x_0²] of the cost-to-go from step 0, [n; n] with any batch
        axes: the last carry of the Hessian recursion, after step 0's own cost
        has entered it. Together with the value gradient {!backward_lin}
        returns it is the value function
        [V (δ) = ½ δᵀ V_0 δ + Vx_0ᵀ δ + cst] of the linearized model on a
        state deviation [δ] from the point it was linearized at. With [mu]
        damping it is the damped model's Hessian, as the gains are. *)
  }

(** [backward_common ?mu tape] runs the Hessian recursion of the Riccati
    backward pass: per step, [Q_xx], [Q_ux], [Q_uu], the feedback gain
    [K = -Q_uu⁻¹ Q_ux], and the value Hessian [V = sym (Q_xx + Q_uxᵀ K)] the
    next step is built from, from the last step to the first. The factors and
    the gain are retained, and so is the value Hessian at step 0 — the last
    carry of the recursion, which is [∂²/∂x_0²] of the optimal cost-to-go from
    the initial state.

    [mu] is Levenberg-Marquardt damping, a scalar tensor: the value Hessian
    is shifted to [V + μ I] before every step's [Q] blocks are formed, which
    is [Q_uu + μ BᵀB], [Q_ux + μ BᵀA] and [Q_xx + μ AᵀA] at once, and is what
    makes the pass stable when the loss curvature alone is not positive
    definite. It costs one diagonal addition per step, not three products.
    [mu] may instead hold one scale per batch member, broadcast against the
    state dimension: the members are then damped apart, which is what a batch
    whose members have different curvature needs. It is a tensor and not a
    [float] so that a schedule can be carried through a traced loop; omit it
    for exactly no damping (omitting it skips the shift, while passing a zero
    adds it, for one diagonal addition per step).

    The result does not depend on the linear terms of the problem, which is
    the whole point: the primal solve and every tangent of it share it. A
    regularized [Q_uu] that is not positive definite gives a NaN Cholesky
    factor, and every quantity computed from it is NaN: a caller that damps
    retries with a larger [mu] (see [Dilqr.Solver.solve]). *)
val backward_common
  :  ?mu:(float, 'b, 'd) Nx.t
  -> (float, 'b, 'd) tape
  -> (float, 'b, 'd) common

(** [costate tape] is the primal costate [λ_{k+1}] at each step, shape
    [horizon; n]: row [k] is the value gradient the local model's own linear
    terms give at the state step [k] starts from ([λ_K = ∂φ/∂x], and
    [λ_k = A_kᵀ λ_{k+1} + ∂l_k/∂x]).

    A tangent of the local model needs it, and nothing about it depends on the
    tangent: compute it once and share it with every direction of a batch, as
    with {!backward_common}. One [Rune.scan] over the horizon. *)
val costate : (float, 'b, 'd) tape -> (float, 'b, 'd) Nx.t

(** [backward_lin ~common ~tape ~lin] is the linear half of the same pass,
    with the factorization already in hand: the feedforward gain
    [k_k = -Q_uu⁻¹ Q_u] and the value gradient it threads, one step at a
    time, and the expected-decrease coefficients [d1], [d2] (one scalar per
    member): [d1 = Σ k_kᵀ Q_u ≤ 0], the modelled first-order decrease, and
    [d2 = Σ k_kᵀ Q_uu^μ k_k ≥ 0], the curvature the gains actually used. Since
    [Q_uu^μ k_k = -Q_u] the two are negatives of each other, and [d2] is
    returned for the line search's model [α d1 + ½ α² d2] rather than
    recomputed.

    The fourth result is the value gradient at step 0, [Vx_0 = ∂/∂x_0] of the
    optimal cost-to-go, [n] with any batch axes: the last carry of the same
    recursion, after step 0's own linear terms have entered it. It is the
    gradient of the value function, not the costate: the two differ by
    [K_0ᵀ Q_u,0] whenever the model's own control gradient does not vanish.

    Cheap: two products with the value gradient and one triangular solve per
    step. Called once for the primal linear terms, and once per tangent batch
    by {!solve_jvp}. *)
val backward_lin
  :  common:(float, 'b, 'd) common
  -> tape:(float, 'b, 'd) tape
  -> lin:(float, 'b, 'd) lin
  -> (float, 'b, 'd) gains
     * (float, 'b, 'd) Nx.t
     * (float, 'b, 'd) Nx.t
     * (float, 'b, 'd) Nx.t

(** [backward ?mu ~tape ~lin] is {!backward_common} followed by
    {!backward_lin}: the whole Riccati pass over the horizon as one scan. *)
val backward
  :  ?mu:(float, 'b, 'd) Nx.t
  -> (float, 'b, 'd) tape
  -> lin:(float, 'b, 'd) lin
  -> (float, 'b, 'd) gains
     * (float, 'b, 'd) Nx.t
     * (float, 'b, 'd) Nx.t
     * (float, 'b, 'd) Nx.t

(** The Gaussian the local model puts on the initial state: the value function
    the backward pass leaves at step 0, fused with a prior. *)
type ('a, 'b, 'd) initial =
  { mean : ('a, 'b, 'd) Nx.t (** [n], with any batch axes *)
  ; precision : ('a, 'b, 'd) Nx.t (** [n; n], with the same axes *)
  }

(** [initial_deviation ~common ~value_grad] is the local model's minimizer in
    [x₀], as a deviation from the point the tape was linearized at:
    [−V₀⁻¹ Vx₀] with [V₀] the value Hessian, the prior the tape already carries
    included. It is {!val-initial_condition} with no prior passed, and it is
    what a solve whose initial state is a free variable steps by — the local
    model is quadratic in [x₀], so the step is the Newton one.

    [V₀] must be positive definite: without a prior in the step-0 cost the
    block has nothing to regularize it, and a model whose curvature leaves it
    indefinite gives a NaN step. *)
val initial_deviation
  :  common:(float, 'b, 'd) common
  -> value_grad:(float, 'b, 'd) Nx.t
  -> (float, 'b, 'd) Nx.t

(** [initial_response ~common ~tape ~residual] is the trajectory perturbation a
    free initial state adds to a tangent solve: the local model's step in [x₀]
    that cancels [residual] — the leftover a pinned sweep leaves in the
    stationarity condition of [x₀] — and the closed loop's response to it, with
    no feedforward of its own. It is the transpose of what the implicit VJP
    ([Dilqr.bwd]) does for a free initial state, and {!val-solve_jvp} and
    [Solver.tangent_solve] both run it. *)
val initial_response
  :  common:(float, 'b, 'd) common
  -> tape:(float, 'b, 'd) tape
  -> residual:(float, 'b, 'd) Nx.t
  -> (float, 'b, 'd) Nx.t * (float, 'b, 'd) Nx.t

(** [initial_condition ~common ~value_grad ~nominal ~prior] is the Gaussian
    the local quadratic model implies for the initial state.

    The recursion leaves the value function
    [V (δ) = ½ δᵀ V_0 δ + Vx_0ᵀ δ + cst] on a deviation [δ] from [nominal]
    ({!backward_common}'s [value_hessian] and {!backward_lin}'s fourth
    result). With [prior] as [N (μ, Λ⁻¹)] on the absolute state, its cost in
    deviation coordinates has gradient [Λ (nominal − μ)] and Hessian [Λ] at
    [δ = 0], so the joint cost is quadratic with precision

    {[
    P = V_0 + Λ
    ]}

    and stationary point [δ* = −P⁻¹ (Vx_0 + Λ (nominal − μ))]. Omit [prior]
    when the tape's own step-0 cost already holds it — which is how a solve
    with a free initial state prices it, the prior being that solve's boundary
    condition — and the answer is the stationary point of the value function
    itself, [δ* = −V_0⁻¹ Vx_0], at [P = V_0].

    The returned [mean] is [nominal + δ*] and the returned [precision] is
    [P]; the covariance is [P⁻¹], two triangular solves against the Cholesky
    factor of [P] ([Nx.cholesky] on the returned precision).

    This is the truncation point's message from the future, in the sense of
    the information-form (backward) Kalman smoother: for a linear dynamics
    with Gaussian losses, the model is exact and [mean], [precision] are the
    marginal posterior mean and precision of [x_0] under the prior and every
    observation. For a nonlinear problem they are the same Gauss-Newton
    (Laplace) approximation the iLQR iteration itself uses, at whatever
    trajectory the tape was linearized at.

    [P] must be positive definite; otherwise the Cholesky factor is NaN and so
    is the mean. The prior's precision — or, without one, the tape's step-0
    cost — is the only regularizer of the block, so it must be proper: a free
    initial state whose local model is not strictly convex in [x_0] has no
    Gaussian here, and every quantity is NaN. Nothing is validated:
    [nominal] and [value_grad] must be [[n]] with the same batch axes, and a
    prior [[n]] and [[n; n]] with those too. *)
val initial_condition
  :  common:(float, 'b, 'd) common
  -> value_grad:(float, 'b, 'd) Nx.t
  -> nominal:(float, 'b, 'd) Nx.t
  -> prior:((float, 'b, 'd) Nx.t * (float, 'b, 'd) Nx.t) option
  -> (float, 'b, 'd) initial

(** A solution trajectory, as one tensor per trajectory. *)
type ('a, 'b, 'd) solution =
  { xs : ('a, 'b, 'd) Nx.t (** [horizon + 1; n] *)
  ; us : ('a, 'b, 'd) Nx.t (** [horizon; m] *)
  }

(** [solve ?mu ~tape ~x0] is the solution of the quadratic problem: the Riccati
    backward pass, then the gain rollout from [x0] under the linearized
    dynamics. Pure tensor code with static control flow: traceable and
    jittable, and differentiable — but differentiating this code differentiates
    the Cholesky factorization too. {!solve_jvp} is the derivative the iLQR
    solver needs.

    [mu] damps the backward pass (see {!backward_common}); the rollout is the
    same either way. *)
val solve
  :  ?mu:(float, 'b, 'd) Nx.t
  -> (float, 'b, 'd) tape
  -> x0:(float, 'b, 'd) Nx.t
  -> (float, 'b, 'd) solution

(** The tangent of a tape's first-order data: what {!solve_jvp} consumes.

    The fields are the tangents of [A], [B], the dynamics value [f], the loss
    gradient, and the terminal gradient. The tangents of the quadratic blocks
    ([lxx], [luu], [lux], [φ_xx]) are not part of a tangent: the argmin's
    derivative is taken through the KKT system, whose matrix is the primal's,
    so they never enter. *)
type ('a, 'b, 'd) tangent =
  { da : ('a, 'b, 'd) Nx.t (** ∂A_k along the tangent, shape [horizon; n; n] *)
  ; db : ('a, 'b, 'd) Nx.t (** ∂B_k, shape [horizon; n; m] *)
  ; df : ('a, 'b, 'd) Nx.t
    (** ∂f_k, the tangent of the dynamics' value at the nominal step, shape
        [horizon; n]. It is what drives the tangent trajectory; a change of
        [A] or [B] at a fixed nominal does not. *)
  ; dlx : ('a, 'b, 'd) Nx.t (** ∂(∂l_k/∂x), shape [horizon; n] *)
  ; dlu : ('a, 'b, 'd) Nx.t (** ∂(∂l_k/∂u), shape [horizon; m] *)
  ; dfx : ('a, 'b, 'd) Nx.t (** ∂(∂φ/∂x) at the final state, shape [n] *)
  }

(** [solve_jvp ~common ~tape ~costate ~tangent ~dx0 ~free_initial] is the
    tangent of {!val-solve}'s solution for the data tangent {!tangent} and the
    initial state tangent [dx0]: the derivative of the argmin along one
    direction in the space of problems. [free_initial] says which argmin: with
    it the initial state is a variable of the problem, so the tangent also
    satisfies its stationarity and [dx0] reaches nothing — the third sweep adds
    the local model's step in [x₀] and the closed loop's response to it, which
    is the transpose of what the implicit VJP ([Dilqr.bwd]) does for a free
    initial state.

    Linear in the tangent data and in [dx0], which is what lets one call serve
    a whole batch of directions: give the {!tangent} tensors and [dx0] a
    leading direction axis ([horizon; k; n; n] and so on) and the result is
    [k; horizon + 1; n] and [k; horizon; m]. The factorization in [common] and
    the [costate] are then paid for once, outside the directions.

    This takes the tangents of the first-order data as a materialized
    {!tangent}, which is the largest direction-multiplied tensor of the whole
    computation. A problem-level caller should prefer
    [Dilqr.Solver.tangent_solve], which runs the same {!tangent_step} and
    {!tangent_roll_step} but computes those tangents step by step and never
    stores them.

    Three sweeps, and no Cholesky factor or triangular solve differentiated:

    {v
      G_0 = dx0,   G_{k+1} = A_k G_k + δf_k
      X_k = δlx_k + δA_kᵀ λ_{k+1} + lxx_k G_k      (X_K = δfx + φ_xx G_K)
      U_k = δlu_k + δB_kᵀ λ_{k+1} + lux_k G_k
      E_K = X_K
      q̂_k = U_k + B_kᵀ E_{k+1}
      E_k = X_k + A_kᵀ E_{k+1} + K_kᵀ q̂_k
      v_0 = 0
      δu_k = -Q_uu^μ⁻¹ q̂_k + K_k v_k,   v_{k+1} = A_k v_k + B_k δu_k
      δx_k = G_k + v_k
    v}

    with [λ] the [costate] of the tape's own linear terms and [Q_uu^μ] the
    regularized factor in [common]. So a direction costs one sweep of
    [n]-vectors and two products with the tape's Hessian blocks per step: it is
    cheaper than the primal's Hessian recursion, which is the point of sharing
    [common].

    {b The adjoint law.} This map is the transpose of the implicit VJP that
    [Dilqr] runs ([Dilqr.bwd]) within the idealization they share: for every
    cotangent [ȳ] on the trajectory and every tangent,

    {v
      ⟨ȳ, δτ⟩ = ⟨cotangent on A, δA⟩ + ⟨cotangent on B, δB⟩
              + ⟨cotangent on f, δf⟩ + ⟨cotangent on l_τ, δl_τ⟩
              + ⟨cotangent on φ_x, δφ_x⟩ + ⟨gradient on x₀, dx0⟩
    v}

    so a scalar objective gets the same derivative in both modes. That law is
    the test: it holds pointwise, needs no step size, and fails loudly if
    either side is off by a term. The test suite checks it for random tapes at
    fixed points, and checks {!solve_jvp} against central differences of
    {!val-solve}. *)
val solve_jvp
  :  common:(float, 'b, 'd) common
  -> tape:(float, 'b, 'd) tape
  -> costate:(float, 'b, 'd) Nx.t
  -> tangent:(float, 'b, 'd) tangent
  -> dx0:(float, 'b, 'd) Nx.t
  -> free_initial:bool
  -> (float, 'b, 'd) solution

(** [rollout ~dyn ~x0 ~xs ~us ~gains ~alpha] integrates the {e true}
    dynamics under the control law [û_k = ū_k + α k_k + K_k (x̂_k - x̄_k)],
    returning the new state path [[horizon + 1; n]] and control path
    [[horizon; m]] as one scan. [xs] is [[horizon + 1; n]] and [us] is
    [[horizon; m]], with any batch axes between the horizon and the
    dimensions. One line-search trial. *)
val rollout
  :  dyn:
       (k:(float, 'b, 'd) Nx.t
        -> (float, 'b, 'd) Nx.t
        -> (float, 'b, 'd) Nx.t
        -> (float, 'b, 'd) Nx.t)
  -> x0:(float, 'b, 'd) Nx.t
  -> xs:(float, 'b, 'd) Nx.t
  -> us:(float, 'b, 'd) Nx.t
  -> gains:(float, 'b, 'd) gains
  -> alpha:float
  -> (float, 'b, 'd) Nx.t * (float, 'b, 'd) Nx.t

(** [rollout_tensor ~dyn ~x0 ~xs ~us ~gains ~alpha] is {!rollout} with the
    step size as a scalar tensor. A traced line search passes [alpha] as an
    argument of the compiled trial, so one program serves every trial step;
    with a host [float] each step would be a separate program. *)
val rollout_tensor
  :  dyn:
       (k:(float, 'b, 'd) Nx.t
        -> (float, 'b, 'd) Nx.t
        -> (float, 'b, 'd) Nx.t
        -> (float, 'b, 'd) Nx.t)
  -> x0:(float, 'b, 'd) Nx.t
  -> xs:(float, 'b, 'd) Nx.t
  -> us:(float, 'b, 'd) Nx.t
  -> gains:(float, 'b, 'd) gains
  -> alpha:(float, 'b, 'd) Nx.t
  -> (float, 'b, 'd) Nx.t * (float, 'b, 'd) Nx.t

(** [rollout_linearized ~tape ~gains ~x0] integrates the linearized dynamics
    [x_{k+1} = A_k x_k + B_k u_k] under [u_k = k_k + K_k x_k] from [x0], as
    one scan. It is {!val-solve}'s forward pass, and — with the gains of a
    perturbed pass — the last step of the implicit VJP. *)
val rollout_linearized
  :  tape:(float, 'b, 'd) tape
  -> gains:(float, 'b, 'd) gains
  -> x0:(float, 'b, 'd) Nx.t
  -> (float, 'b, 'd) Nx.t * (float, 'b, 'd) Nx.t

(** The Gaussian the local model puts on its whole latent trajectory.

    The local quadratic model of one linearization — the {!tape} — is quadratic
    in [z = (x₀, u₀ … u_{K−1})] once the dynamics has been eliminated, and its
    Hessian factorizes exactly along the horizon:

    {[
      J (z) − J (z⋆) = ½ Δx₀ᵀ P Δx₀ + Σ_k ½ ‖U_k Δw_k‖²
      Δw_k = (u_k − ū_k) − k_k − K_k (x_k − x̄_k)
    ]}

    with [z⋆] the model's minimizer, [P] the precision of the initial state
    ([V₀], with the prior the tape already carries, or [V₀ + Λ] for one passed
    in), [U_k] the Cholesky factor of [Q_uu,k = l_uu + BᵀV B], [K] the
    feedback gain, [k] the feedforward one, and [(x̄, ū)] the nominal
    trajectory the tape was linearized at. The innovations [(Δx₀, Δw)] are
    therefore independent Gaussians of covariances [(P⁻¹, Q_uu,k⁻¹)], and the
    map between them and [(z − z⋆)] is triangular with a unit diagonal: its
    Jacobian is one.

    Three things follow, and none of them needs a dense covariance or an
    inverse beyond one triangular solve per block:

    - {!Laplace.val-mean} is [z⋆]: the policy's rollout from the initial state's mean;
    - {!Laplace.val-sample} draws the innovations and rolls the linear response out;
    - {!Laplace.val-log_prob} is the innovations' density, so it needs no log
      determinant of the joint.

    This is the truncation point's message of the Riccati pass read the other
    way round: for a linear dynamics with Gaussian losses the model is exact
    and this is the posterior itself; for a nonlinear one it is the
    Gauss-Newton (Laplace) approximation at whatever trajectory the tape was
    linearized at. The factors are the ones the primal pass computes anyway
    ({!backward_common}'s [quu_chol] and [feedback], {!backward_lin}'s
    feedforward gain), so a caller that already ran them pays one extra scan.

    Nothing here is stopped: a caller that wants the Gaussian to be a value of
    the local model — as a variational covariance is — detaches the record's
    tensors and the one scale it passes to {!Laplace.val-sample} and {!Laplace.val-log_prob}.
    The tape's nominal is what carries the gradient in that case. *)
module Laplace : sig
  type ('a, 'b, 'd) t =
    { nominal : ('a, 'b, 'd) solution
      (** the trajectory the tape was linearized at: [(x̄, ū)]. The Gaussian's
          mean is {!Laplace.val-mean}'s, which is this plus the policy's rollout. *)
    ; feedback : ('a, 'b, 'd) Nx.t (** [K_k], [horizon; m; n] *)
    ; feedforward : ('a, 'b, 'd) Nx.t (** [k_k], [horizon; m] *)
    ; quu_chol : ('a, 'b, 'd) Nx.t
      (** [U_k], the upper Cholesky factor of [Q_uu,k], [horizon; m; m] *)
    ; initial : ('a, 'b, 'd) initial option
      (** the initial state's block, [None] when it is fixed to the nominal's:
          then there is no factor over [x₀] and every draw starts there *)
    }

  (** [make ?mu tape ~nominal ~prior] is the local model's Gaussian when the
      initial state is a latent. [prior] is [(mean, precision)] of a Gaussian
      on the absolute state when the caller holds one outside the tape, and
      [None] when the tape's own step-0 cost already holds it — which is how a
      solve with a free initial state prices it.

      The undamped [Q_uu] must be positive definite: where the model's
      curvature leaves it indefinite its factor is NaN and so is every draw and
      every density, as in {!val-initial_condition}. [mu] is the escape hatch
      — it damps the pass as a solve's regularization does, so the Gaussian is
      then the damped model's, a different (stricter) model rather than an
      approximation to the undamped one. The undamped model is the default.

      The tape must be the linearization at [nominal], and neither carries
      batch axes: this is one trajectory's Gaussian. *)
  val make
    :  ?mu:(float, 'b, 'd) Nx.t
    -> (float, 'b, 'd) tape
    -> nominal:(float, 'b, 'd) solution
    -> prior:((float, 'b, 'd) Nx.t * (float, 'b, 'd) Nx.t) option
    -> (float, 'b, 'd) t

  (** [make_fixed ?mu tape ~nominal] is the same Gaussian when the initial
      state is not a latent: it is the nominal's, there is no factor over
      [x₀], and the Gaussian is over the controls alone. *)
  val make_fixed
    :  ?mu:(float, 'b, 'd) Nx.t
    -> (float, 'b, 'd) tape
    -> nominal:(float, 'b, 'd) solution
    -> (float, 'b, 'd) t

  (** [mean ~tape t] is the Gaussian's mean: the local model's minimizer, which
      is the control law's rollout from the initial state's mean (or from the
      nominal's initial state when that one is fixed). One scan; the same
      [tape] the Gaussian was built from. *)
  val mean : tape:(float, 'b, 'd) tape -> (float, 'b, 'd) t -> (float, 'b, 'd) solution

  (** [sample ~tape t ~log_scale ~key ~n_samples] draws from the Gaussian with
      every covariance scaled by [exp (2 · log_scale)]: the innovations
      [(Δx₀, Δw_k)] are drawn independently with covariances
      [(e^{2s} P⁻¹, e^{2s} Q_uu,k⁻¹)] and the linear response to them is rolled
      out, so a draw is

      {[
        x₀ = x₀⋆ + e^s U_P⁻¹ ξ₀,  u_k = ū_k + k_k + K_k δx_k + e^s U_k⁻¹ ξ_k
      ]}

      with [δx] the linearized dynamics' response, measured from the nominal
      trajectory [(x̄, ū)]. The draw is centred on the nominal, not on the
      mode: at [δx = 0] the control is [ū_k + k_k], which is the mode's own
      control at step [k], so [k_k] is not added on top of it. [s = 0] is the Laplace
      approximation; one scalar for every block keeps the family stationary in
      the horizon, which is the one parameter worth learning — a shape the
      local model gets wrong can be widened or narrowed without giving [q] a
      covariance per step.

      The result is a {!solution} with a sample axis between the horizon and
      the dimensions: [xs] is [[horizon + 1; n_samples; n]] and [us]
      [[horizon; n_samples; m]], so row 0 of [xs] is the batch of initial
      states. Raises [Invalid_argument] if [n_samples] is not positive. *)
  val sample
    :  tape:(float, 'b, 'd) tape
    -> (float, 'b, 'd) t
    -> log_scale:(float, 'b, 'd) Nx.t
    -> key:'d Nx.Rng.key
    -> n_samples:int
    -> (float, 'b, 'd) solution

  (** [log_prob ~tape t ~log_scale ~x0 ~us] is the log density of that Gaussian
      at [(x0, us)], summed over the latents: one value per member of a batch.
      [x0] is [[batch…; n]] and [us] is [[horizon; batch…; m]], the shapes a
      recognition holds its draws in; [x0] is read against the initial state's
      mean and [us] against the nominal's controls.

      The density is the innovations' — no determinant of the joint — because
      the map between the two is triangular with a unit diagonal. Each factor
      is scaled by [e^{-s}], which is the precision factor of [e^{2s} Σ]: the
      scale needs no case of its own. *)
  val log_prob
    :  tape:(float, 'b, 'd) tape
    -> (float, 'b, 'd) t
    -> log_scale:(float, 'b, 'd) Nx.t
    -> x0:(float, 'b, 'd) Nx.t
    -> us:(float, 'b, 'd) Nx.t
    -> (float, 'b, 'd) Nx.t
end

(** The per-step inputs of the tangent backward pass, with the horizon as their
    leading axis. A composition that streams the linearization instead of
    materializing a {!tangent} (as [Dilqr.Solver.tangent_solve] does) fills one
    of these per step and calls {!tangent_step}. Construct the structure with
    [Nx.Ptree.instantiate (module Tangent_rows)]. *)
module Tangent_rows : sig
  type ('a, _) t =
    { a : 'a (** ∂f_k/∂x, shape [horizon; n; n] *)
    ; b : 'a (** ∂f_k/∂u, shape [horizon; n; m] *)
    ; da : 'a (** its tangent, [horizon; n; n] *)
    ; db : 'a (** [horizon; n; m] *)
    ; lxx : 'a (** ∂²l_k/∂x², [horizon; n; n] *)
    ; lux : 'a (** ∂²l_k/∂u∂x, [horizon; m; n] *)
    ; lx : 'a (** the costate [λ_{k+1}], [horizon; n] *)
    ; dlx : 'a (** the tangent of the loss gradient, [horizon; n] *)
    ; dlu : 'a (** [horizon; m] *)
    ; g : 'a (** the tangent trajectory [G_k], [horizon; n] *)
    ; fb : 'a (** the feedback gain [K], [horizon; m; n] *)
    }

  val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> ('a, 'd) t -> ('b, 'e) t
end

(** The per-step inputs of the tangent gain rollout. *)
module Tangent_roll_rows : sig
  type ('a, _) t =
    { a : 'a (** ∂f_k/∂x, [horizon; n; n] *)
    ; b : 'a (** ∂f_k/∂u, [horizon; n; m] *)
    ; chol : 'a (** the upper Cholesky factor of [Q_uu^μ], [horizon; m; m] *)
    ; fb : 'a (** the feedback gain [K], [horizon; m; n] *)
    ; q : 'a (** the tangent feedforward [q_k], [horizon; m] *)
    }

  val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> ('a, 'd) t -> ('b, 'e) t
end

(** [tangent_step ~e row] is [(q, e')]: one step of the tangent backward pass,
    the tangent feedforward [q_k] and the next [e]. Linear in its inputs, so it
    serves a batch of directions as it stands. *)
val tangent_step
  :  e:(float, 'b, 'd) Nx.t
  -> ((float, 'b, 'd) Nx.t, 'd) Tangent_rows.t
  -> (float, 'b, 'd) Nx.t * (float, 'b, 'd) Nx.t

(** [tangent_roll_step ~v row] is [(δu, v')]: one step of the tangent gain
    rollout, a triangular solve against the shared factor. *)
val tangent_roll_step
  :  v:(float, 'b, 'd) Nx.t
  -> ((float, 'b, 'd) Nx.t, 'd) Tangent_roll_rows.t
  -> (float, 'b, 'd) Nx.t * (float, 'b, 'd) Nx.t
