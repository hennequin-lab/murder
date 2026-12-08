# Changelog

All notable user-visible changes. Internal refactors, tests, and formatting
changes do not need an entry.

## Unreleased

### kinetix

- New package (`kinetix`, `kinetix.render`, `kinetix.eval`, `kinetix-eval`): a
  port of Kinetix and Jax2D on Nx and Rune — level I/O over the 74 bundled
  `s`/`m`/`l` levels, closed-form 2-D collision manifolds, scanned Gauss–Seidel
  solver, device-side pixel rasteriser, five observation and three action
  encodings, procedural samplers, raylib viewer and evaluation metrics.
- Differentiable rollouts (`Kinetix.Rollout`): `Vec2.normalize`
  (`Vec2.normalize_eps = 1e-6`), `Vec2.norm`, `Vec2.hypot` and inactive-slot
  denominators are regularised across zero; `Rollout.step`, `Rollout.actions`
  and `Rollout.scan` run the masked episode transition and joint
  policy-environment loop inside one `Rune.scan` (with optional `~remat` and
  `~reset`); `Reward.goal_offset`, `Action.channels`, `Action.effort` and
  `Observation.ptree` expose smooth per-step loss signals and structures for
  `Rune.vmap`, `Rune.jit`, `Rune.value_and_grad` and `Sofo`.

### classic-attractors

- New package: the Lorenz, Rössler, Thomas, Halvorsen, Aizawa and driven Duffing
  attractors, each with its vector field, a `simulate` that draws runs from
  random initial conditions, and a `snippets` that cuts one long Runge–Kutta
  run into shuffled chunks. Both integrate with `Jera`'s `Ode.rk4` and return
  `[n_steps; n; dim]` tensors.

### mjc

- New package: a differentiable physics engine on Nx and Rune, private until its
  API settles. What it does, and what it was measured against:

  - **Parity with MuJoCo 3.17**, not resemblance. Every stage (forward
    kinematics, mass matrix, bias, passive forces, collision, constraint
    assembly) is compared against the C engine's own arrays on a recorded corpus,
    and the whole step is compared against `mj_step`. On hopper, walker and
    humanoid, 1000 of 1000 recorded states resynchronise within 1e-8, with the
    active-set rows and the contacts matching at every state; worst cases are
    8.46e-12, 3.89e-11 and 4.35e-10.
  - **Joints** hinge, slide, ball, free; **geoms** plane, sphere, capsule, box,
    cylinder; joints limits and tendon limits; equality constraints; contacts
    with per-contact `condim`, friction loss and exclusions. Models whose
    geom pairs have no implementation (all convex pairs, every heightfield) are
    refused *by name* by `Collision.unsupported_pairs` rather than silently
    ignored.
  - **Actuators, transmissions, tendons, sensors**, with MuJoCo's position,
    velocity, general, motor and damper gains.
  - **Differentiable**: `Rune.value_and_grad` over the step, with respect to
    both the state and the model's parameters, since the model is a tree of
    tensors like the state. Contact geometry is deliberately not differentiated;
    the KKT rule supplies the trajectory derivative, as MuJoCo and MJX do.
  - **Device polymorphism**: the compiled step runs on the host or on the
    machine's AMD iGPU, bit-identically, with the same code. 4.44e-15 (hopper)
    and 3.63e-16 (walker) of relative difference over 100/50 steps.
  - **The row solve stops when its KKT conditions hold**, so a solve costs one
    or two rounds of its `iters × 8` budget instead of all of them: 9-14x on the
    compiled step for `boxes2`, `hopper` and `walker`, at an answer that agrees
    with a full-budget solve to 2.2e-12 relative. `Solver.kkt_tolerance` is the
    threshold; `~stop:0.` restores the fixed schedule.
  - **Throughput**: one whole step over a batch, `doc/perf.md` §14. Humanoid
    (nv = 27) 124.66 us/env-step at 1024 lanes on the iGPU, 8022 env-steps/s,
    7x one MuJoCo core; hopper 5.81 us at the same batch. Single-environment
    use is slower than MuJoCo (82-11400 us), which is what the batch buys.
  - **The `.mjcb` interchange**: compiled models load without linking or
    installing MuJoCo; the converter is a development-time Python module
    (`tools/mjcb.py`) and the format is documented with its field list.
  - **float32 as well as float64**, one engine at two widths. Every module is
    dtype-generic; `Model.cast` moves a model between them, and the dtype is read
    off the model rather than passed beside it. Accuracy, from recorded
    mid-trajectory states over 30 steps: 1.47e-07 (hopper), 1.71e-06 (humanoid),
    4.38e-06 (walker), 6.13e-05 (a contact-heavy stacking model), with the active
    set agreeing at every step. A caveat that matters: float32 is not
    bit-comparable with float64, because contact activation is a hard threshold,
    so a model whose resting pose puts a distance within one rounding of the
    margin can disagree about which contacts exist (`bench/f32.ml` shows both
    cases). The float64 parity gates are unchanged.
  - The README carries a five-step worked example — write a model, load it, step
    it, differentiate it, checkpoint it — which CI builds and runs.

  Not yet: the convex contact path beyond the eight implemented geom pairs, and
  heightfields.

### geom

- Imported from `hennequin-lab/geom`.
- Multivectors and motors carry nx's device set, as `'d Cga.t` and
  `'d Motor.t`: an operation computes where its operands lie. Constructors from
  numbers (`scalar`, `one`, `basis`, `e`, `of_array`, `point3`, `Cga.einf`,
  `Motor.translate3`) give host values.
- `Motor.compose []` raises `Invalid_argument`, where it was `Motor.one`: an
  empty list names no device set to make `one` on.
- `Geom_robot`: configurations, motions and twists are `'d Robot.q`,
  `'d Robot.motion` and `'d Robot.twist`, and `Task.t`, `Ik.state` and
  `Ik.result` take the device set of their targets and configurations. A model
  holds host motions: `joint_spec.origin` and `frame_spec.pose` are `Nx.host`.
- `Geom_viz` and `Geom_robot_viz` take objects, motions and configurations of
  any device set and read them on the host. `Camera.view` is a host motor, and
  `Frame.rgba` a host image.
- `Cga.distance` of two coincident points is `0.`, with derivative `0.`.
  Rounding could leave their `distance2` below zero, and the distance was NaN.

### cmdargs

- Imported from `hennequin-lab/cmdargs`; now a local package.

### dilqr

- Imported from `hennequin-lab/dilqr-raven`.
- The user-facing solves are `solve_adaptive` and `solve_fixed`, each returning
  a reusable solve closure. One custom JVP carries both implicit derivatives:
  forward mode runs its tangent map, and reverse mode applies the implicit VJP
  as that map's transpose. `Rune.grad` and `Rune.jvp` therefore apply to the
  same function; `Dilqr.Jvp` is gone. The flat `solve_ilqr*` names are gone.
- `solve_adaptive` compiles its tensor kernels through `Solver.compile` when
  `~beam` or `~parallel` is supplied, and runs eagerly otherwise; the host
  keeps the regularization and line-search control flow either way.
- `Solver.compile` returns the adaptive solve with its traceable kernels
  (dynamics and cost scans, linearization and Riccati pass, line-search
  rollout) compiled by `Rune.jit`, with `~beam` and `~parallel` for the kernel
  search. The host keeps the regularization retries and line-search control
  flow.
- `Lqr.rollout_tensor` is `Lqr.rollout` with the step size as a scalar tensor,
  so a traced line search can pass it as an argument.
- Forward-mode differentiation: the same solves have an implicit JVP,
  sharing one Riccati factorization across a whole batch of directions
  (`Lqr.backward_common`, `Lqr.solve_jvp`, `Solver.tangent`). `Lqr` also gains
  `costate`, `solve` and the two-half `backward_common`/`backward_lin` split,
  and `mu` is a scalar tensor there.
- The forward-mode tangent sweeps compute the tangents of the first-order data
  step by step (`Solver.tangent_solve`, `Lqr.tangent_step`,
  `Lqr.tangent_roll_step`) instead of materializing a tangent tape, so a
  direction costs `O (horizon · (n + m))` rather than
  `O (horizon · (n² + n·m))`.
- `Lqr.backward_common` retains the value Hessian at the horizon's start
  (`common.value_hessian`), and `Lqr.backward_lin` and `Lqr.backward` return
  the value gradient there as a fourth result. Both were already the last
  carries of the two recursions and were discarded. The new
  `Lqr.initial_condition` fuses that value function with a Gaussian prior on
  the initial state, returning the mean and precision the local model implies
  for `x_0` — the truncation-point message of the Riccati pass. Its prior is
  `~prior:(mean * precision) option`: a solve whose free initial state is
  priced by the tape's own step-0 cost passes `None`, and then the call is the
  stationary point of the value function itself.
- The reverse pass no longer unrolls the horizon (its costate recursions are
  scans), and `loss_of_taus` is one scan rather than one loss per step. The
  local model's expected-decrease coefficient `d2` is `-d1`, as it always was
  numerically.
- Ported to raven 19a5d88: the problem and every tensor type take the device
  set of their tensors (`('w, 'p, 'd) Problem.t`, `('w, 'd) Problem.value`,
  `(float, 'w, 'd) Lqr.tape`), `inputs problem` describes the inputs at that
  set, and `Lqr.Rows`, `Lqr.Tangent_rows` and `Lqr.Tangent_roll_rows` are
  `('a, _) t` structures, as a parameter record now is.
- `solve_fixed` (and `Solver.solve_fixed`) take `~max_iters` instead of
  `~iters`: the budget is an upper bound, and the solve stops when the batch
  has converged. Because it stops on its own test now, a solve that used to run
  a given number of iterations converges a little less far than the same count
  did; raise the budget or lower `~conv_threshold` where that matters. `Solver.t` gains `iters`, the number of iterations the solve
  ran; a batch spends its slowest member's.
- The fixed solve's line search is recursive: it tries the trial steps in
  order and stops at the first the batch accepts, each level a `Rune.cond`
  branch, so a level nobody reaches computes nothing. It selects the largest
  accepted step, as the adaptive solve does, where it used to take the argmin
  of the accepted trials' costs (and its Armijo test applied `c1` twice).
- Batched fixed solves take one step and one damping schedule for the whole
  batch: a trial is accepted when every member that has not converged
  satisfies Armijo at it, so the batch moves at the step its slowest member
  can take. A converged member is frozen and does not vote, so it cannot veto
  the others. The implicit derivative is still taken member by member.
- `Dilqr.Damping` is how a solve damps: `Off`, `Fixed of float` (one absolute
  strength) or `Adaptive of Regularisation.t`, with `Damping.default` —
  adaptive — the default for both solves. It replaces the fixed solve's
  `~mu`/`~reg` pair, which could be given together, and the adaptive solve's
  `~reg`. An adaptive strength is a fraction of each member's own value-Hessian
  scale, so members whose curvature differs are damped alike; the schedule is
  carried through the traced loops as tensors. `~conv_threshold` sets the fixed
  solve's stopping test.
- `Lqr.backward_common` shifts the damping into the value Hessian
  (`V + μ I`) instead of adding Tassa's three terms one by one: expanding the
  shift gives exactly those terms, so a damped pass costs one diagonal
  addition per step. `mu` may hold one strength per batch member.
  `Regularisation.floor` names the floor of a schedule.
- New `Lqr.Laplace`: the local quadratic model's Gaussian over its whole latent
  trajectory, `(x₀, u)`. The model's Hessian factorizes exactly along the
  horizon — the value quadratic in `x₀` plus one form per step in the
  innovation `(u_k − ū_k) − k_k − K_k (x_k − x̄_k)` — so `make` and
  `make_fixed` read it from one tape and the factors a pass already computes,
  `mean` is the model's minimizer, `sample` draws the innovations and rolls the
  linear response out, and `log_prob` is the innovations' density, whose map to
  the trajectory has a unit Jacobian. None of the three needs a dense
  covariance: a draw costs one scan and a density one triangular solve per
  step, and for a linear dynamics with Gaussian losses the Gaussian is the
  posterior itself. `log_scale` is one scalar for every block, and `?mu` damps
  the pass, which is what gives a model whose `Q_uu` is not positive definite
  a Gaussian at all.
- `Problem.t` gains `free_initial`: the step-0 running loss prices the initial
  state, so a solve optimizes it jointly with the controls instead of starting
  from the one it was given. The solve's initial state is then a starting point
  and the trajectory it returns starts where it found, its step 0 being the
  answer. The step is `Lqr.initial_deviation`'s — Newton's, the model being
  quadratic in `x₀` — and both implicit derivatives take it: `Dilqr.bwd`'s
  perturbation gains the closed loop's response to it and returns no cotangent
  on the input state, and `Lqr.solve_jvp` takes `~free_initial` for the same
  reason, `Lqr.initial_response` being the piece the two share. A problem that
  prices `x₀` without a proper prior on it leaves the block singular, and the
  step NaN.

- Batched solves take any number of leading batch axes (`[B1; B2; …]`), the
  shape `Problem.taus_of` has always documented. The problem's own losses and
  the tape are mapped over every axis, the per-member layout reduces over all
  of them and the fixed solve stacks its controls behind them, so a rank-2
  batch solves each member as its own solve would. `Solver.rollout`,
  `Solver.blocks`, `Solver.solve_fixed` and `Dilqr.solve_fixed` now raise
  `Invalid_argument` when the leaves' batch shapes disagree, instead of reading
  the first axis as the batch and mis-solving.
- `Linesearch.accepts` had its Armijo sign inverted: with a negative modelled
  decrease it tested `f < f0 - c1·df`, which accepts a trial that raises the
  cost. It is `f < f0 + c1·df`, the condition the solves test inline, and which
  they (and not the predicate) had been using.
- A solve with `free_initial` counts the initial state's curvature in the line
  search's model. The step is Newton's, so `decrease = Vx₀·d = −dᵀV₀d`: `d1`
  takes `decrease` and `d2` must take `−decrease` with it, `d2 = −d1` as for the
  controls. Without it the model predicted `d1` where a full step buys `½d1`,
  and `~c1 >= 0.5` rejected the full step — the solve then closed a fraction of
  the gap per iteration. Fixed in both solves, eager and compiled.
- The reverse rule differentiates the first-order blocks alone (the dynamics,
  its Jacobians and the loss gradients): the quadratic blocks' cotangents
  cancel identically against the model's own constants, so the nested
  `Rune.grad` no longer traces third-order derivatives of the losses. Verified
  bit-identical to the previous rule, on a problem whose loss Hessians move
  with the parameters.

### ilqr-vae

- Imported from `hennequin-lab/ilqr-vae-raven`.
- The iLQR recognition's covariance is a choice: `Recognition.Iilqr.make` takes
  `?covariance`, `Recognition.Iilqr.kron ()` (the default, the two learned
  factors) or `Recognition.Iilqr.laplace ()`. A kind is one description, so
  what a covariance starts from is its own argument — `kron`'s `?sigma2_time`
  and `?sigma2_space`, `laplace`'s `?damping` — and `make` no longer takes the
  `?space_sigma2` and `?time_sigma2` it used to, which a caller that picked
  the local model's Gaussian could pass all the same. The second kind is the
  local model's Gaussian, one per trial, read from the Riccati pass at the
  solution: its mean is that model's mode, its factors the pass's `Q_uu` and
  gains, and its only learned parameter is one scalar scaling every block —
  so it needs no `n_steps × n_steps` factor and its family does not grow with
  the horizon. The draws are joint over the initial state and the inputs,
  which two independent factors were not, and on a linear-Gaussian model the
  covariance is the exact posterior, so the bound carries no sampling noise.
  `?damping` regularizes the pass for a model whose `Q_uu` is not positive
  definite.
- `Recognition.Iilqr.params` is a variant rather than a record: `Kron` holds
  the two factors and the initial state's scale, `Laplace` one scale and the
  pass's damping. A caller that builds one names the case.
- `Recognition.Iilqr.posterior_mean` and `posterior_initial` take `~params`:
  with the local model's covariance the mean is that model's mode rather than
  the last solve's trajectory, so what the mean is depends on the parameters.
- A free initial state is one solve, not two: the encoder's problem sets
  `Dilqr.Problem.t`'s `free_initial`, so `x₀` is optimized with the controls and
  `?rounds` is gone from `Recognition.Iilqr.posterior_mean` and
  `posterior_initial` (and from their docs). The initial state's mean is now a
  solve output, so its draw carries the solve's implicit VJP — the bound's
  gradient in the model's parameters no longer loses the `x₀` channel, which
  the old fixed-point rounds detached. A trial with a free initial state costs
  about 1.3 times one without instead of 2.7.
- The fixed inner solve runs at most the recognition's iteration count and
  stops earlier when it has converged, so a fixed recognition is a budget
  rather than an exact count. `Recognition.fixed` takes `?conv_threshold` for
  how tightly it should converge, and `?damping` (`Dilqr.Damping.t`, adaptive
  by default) instead of `?mu`.
- Mini-batches are tensors: `Elbo.batch_loss_fixed` takes
  `[batch…; n_steps; n_output]` instead of an array, and the recognitions and
  the bound accept the matching leading trial axes, so a JIT-compiled step can
  take the batch as an argument.
- Trial axes now lead the horizon everywhere: latent inputs are
  `[batch…; n_steps; n_samples; m]`, state paths `[batch…; n_steps + 1; …]`,
  and `Dynamics.integrate` takes `[batch…; n_steps; m]`. The new
  `Dynamics.integrate_samples` is the sample-batched form.
- Ported to raven 19a5d88: every value, component, recognition and model
  type takes the device set of its tensors, named `'s` (`('w, 's) value`,
  `('w, 'p, 's) Dynamics.t`, `('w, 'd, 'l, 'p, 'e, 'r, 's) Model.t`), keys
  are `'s Nx.Rng.key`, and the parameter records are `('a, _) params`
  structures (`('a, 's) params` where one nests another). The constructors
  make host components, as nx's creations do.
- `Model.structure` and `Recognition.gparams_structure` name their parts by
  field alone: a path that was `0.dynamics.w` is `dynamics.w`.
- A recognition can infer the initial state. `Recognition.Iilqr.make` takes
  `?infer_initial`, and `Recognition.gparams` (and so the encoder's
  `Dilqr.Problem.t`) carries the model's `initial_prior`, which is then the
  step-0 running loss of the encoder's control problem — the boundary
  condition that makes `x_0` free. The recognition's posterior over `x_0` is
  the local model's Laplace posterior: its mean is the joint mode, which the
  solve returns, and its covariance is `exp (2 initial_log_scale) · P⁻¹`.
  The precision is a value of the local model, taken stopped in the draws and
  in the density the bound differentiates; `Recognition.Iilqr.posterior_initial`
  reports the pair. A model with such a recognition must pass
  `~initial_prior`; one with the fixed-zero recognition must not, as before.
- `Elbo.batch_loss_fixed` is gone: `Elbo.loss_fixed` already takes a tensor mini-batch, and the two names differed by a rank check and documentation only.
- `Recognition.solve` selects the iLQR inner solver: `Recognition.adaptive` and
  `Recognition.fixed` replace the `?iters` argument of every recognition call,
  `Iilqr.posterior_mean_fixed` folds into `Iilqr.posterior_mean`, and
  `Ilqr_vae.posterior_mean`, `posterior_draws`, `log_prob` and `loss` take
  `?solve`.
- `Recognition.generative` and `Recognition.gparams` no longer carry the
  generative input prior, which no recognition reads, and `generative` no
  longer carries the initial-state prior, which is a parameter:
  `Recognition.t` takes one type parameter fewer.
- `Ilqr_vae.sample_generative`, `predictions` and `predictions_deterministic`
  return the records `Ilqr_vae.generated` and `Ilqr_vae.prediction` instead of
  tuples of same-typed tensors.
- The bound of a recognition that leaves the inputs at the point mass at zero
  (`Lfads ~with_inputs:false`) no longer carries the input prior's term, which
  moved with the prior's scales although there was no input density to weigh.
  `Recognition.infers_inputs` states the case.
- Shapes are checked where they were broadcast into a wrong answer: the latents
  of `Recognition.log_prob`, the batch axes of `Elbo.compute`'s `log_prob`,
  `Elbo.log_prior`'s two tensors, and the dimension axes of
  `Dynamics.integrate` and `integrate_samples`.
- `Iilqr.problem` takes no gparams, which it never read, and takes `?verbose`;
  `Dynamics.Linear.make` takes `?dt_over_tau`; `Model.make` checks both vectors
  of an `initial_prior`; and the decoders use the horizon of the state path
  they are given instead of the model's.
- `Recognition.Iilqr.posterior_initial` returns `Recognition.initial` — a mean
  and a precision — instead of `Dilqr.Lqr.initial`: a caller reading the
  encoder's initial state no longer names dilqr's record, and the conversion
  happens once, inside the recognition.
- Every component constructor takes `~at`, the device set its parameters live
  at: `~at:Nx.Host.on` is the host, as before, and a device placement makes a
  model whose parameters are there (`Covariance.make`, `Initial.make`, the
  priors, the likelihoods, the dynamics and the recognitions).
- A model component is a description, and its parameters are a value of their
  own: none of the component records has a `params` field, `Dynamics.Linear.make`
  and the rest build only the description, and `init` draws the parameters a
  fresh model starts from — `Model.init ~at ~key model`, one subkey per
  component. `Model.make` no longer returns parameters, and `Model.params` is
  gone: building a model allocates nothing, so building one per device costs
  nothing.
- `place` moves a component's parameter value to another placement —
  `Prior.Gaussian.place ~at p`, and the same for every component and for
  `Initial` — with `Nx.Ptree.place`, so a checkpoint can follow the device it
  runs on.
- `Density` is the library's Gaussian log density, written once for the form
  the covariance is held in — `Isotropic`, `Diagonal`, `Cholesky` of the
  covariance, `Precision_cholesky` — so a diagonal costs `O (d)` and a factor
  one triangular solve. `Initial.logp`, the priors and the two recognitions'
  own densities go through it.
- `Model.make` takes no dimensions. Every one of them is a field of a
  component — `n` and `m` of the dynamics, `n_output` of the likelihood,
  `n_steps` of the recognition — so the model reads them from there and only
  checks that the components agree. `Recognition.dims` is still the source of
  the horizon, which no other component knows.
- New sublibrary `ilqr-vae.mpi` (`Ilqr_vae_mpi`): a data-parallel training
  driver. One mini-batch is split over MPI ranks, each rank differentiates the
  bound of its own trials, and the root averages the gradients over the batch,
  updates the parameters and broadcasts them. The batch's key is split per
  trial, so the estimate does not depend on the number of ranks. It needs the
  `mpi` package and an MPI implementation.

### symo

- Dimensions below the stable range are supported. A kind whose irrep vanishes
  at the given dimension is dropped (`Kind.kinds`, `Kind.dim`) instead of every
  `n < 2k` being refused, and a size is accepted when the surviving kinds
  account for the tensor power (`Kind.check`); two permuted axes of dimension
  3 now work, of dimension 2 do not. Because the diagram basis is redundant
  there, `Compiler.compile` keeps a maximal independent subset of the
  components (a pivoted Cholesky of their Gram, `Compiler.independent`), so the
  design matrix is positive definite, the factors identifiable and the
  factor-to-block table a bijection; the estimate is still the exact orbit
  average, which `test_orbit` checks by enumerating the group at `n = 3`.
- The metric averages its samples with a `Rune.vmap` over the sample axis
  instead of a host loop folded at trace time. The compiled step's program used
  to hold one copy of every per-leaf-pair factor estimate per sample, so a model
  with many parameter tensors and more than a few samples could not be compiled
  at all (tolk died on the graph); the program is now the size of one estimate,
  and the sample count is a run-time cost alone.
- `S.ggn` takes `?cotangents`: the samples are the pullbacks of the supplied
  cotangents instead of the unit basis over the output elements, one sample per
  leading-axis entry. A random probe with zero mean and identity covariance
  makes the samples' mean orbit-averaged outer product an unbiased estimate of
  the GGN at one backward pass per probe, whatever the output's width; the
  cotangents' remaining axes must be the output's shape and their placement the
  output's. A high-dimensional output can therefore be sketched at one backward
  pass per probe.
- The optimizer is the damped GGN: `S.ggn ~outputs` builds one gradient per
  output element, `S_g` is their orbit average (EMA'd with `beta_2` and
  debiased), and the step is `theta <- theta - eta (S_g + λI)^{-1} ḡ` by default
  (`S.default`; `form = Root` gives the root-damped variant). Nothing in the
  step reads a host value, so `S.Compiled` jits the whole step into one
  program; `prepare`, `step` and `Compiled.step` take `~samples`, and `State`
  drops `beta_1_t`.
- New `examples/lorenz.ml`: the Lorenz-63 forecasting task of the sofo example,
  sweeping the damping and the learning rate over the damped GGN and drawing
  the best validation curves with hugin.
- Fixed the symmetric basis for a leaf with two permuted axes of one group and a
  free axis: bundling a term with its transpose spans `Sym(W) ⊗ End(F)` and
  misses the `Λ²(W) ⊗ Λ²(F)` part of the symmetric operators, so the estimate
  of `S_g` was not the orbit average and could be indefinite. `Compiler.compile
  ~symmetric:true` now falls back to the full basis in that case; the blocks,
  transport and functional calculus are unchanged.
- Imported from `hennequin-lab/symo-raven`.
- Ported to raven 19a5d88. The orbit machinery and the optimizer run on the
  parameter tree's device set: a `Model` is an `Nx.Ptree.S` declared
  `('a, _) t` with `dims` and `symmetries` at every set; the set is a new
  parameter of `Orbit.S.t`, both `factors`, `Optim.S.tree`, `State.t`, `Mid.t`,
  `state`, `mid` and `Compiled.t`; `random_transform` takes a `'d Nx.Rng.key`,
  `Compiler.t`'s closures run on any set, and `ptree` describes the tree on
  `Nx.host`.

### sofo

- Normalised the compiled optimizer API and sped up `k = 512` whitening: added
  `Optim.step_jit` (single compiled loop step returning `('p, 'd) sketch`),
  removed `Optim.update` and the redundant `placement` argument on
  `sketch_jit`/`update_jit`, and replaced Newton–Schulz (`step_info.q`, `?q`)
  with eager Cholesky whitening (`Nx.cholesky` + `Nx.solve_triangular`) inside
  `Optim.coordinates`.
- The compiled sketch whitens the drawn basis. `Optim.sketch_jit` returns
  `q = (ΘᵀΘ)^{-1/2}` in its `step_info`, computed inside the program by
  Newton–Schulz — matmuls of order `k`, no factorization — and
  `Optim.update_jit` passes it to `Optim.coordinates` as `~q`, so the eager
  solve factors nothing but the sketched GGN. `Optim.coordinates` takes `?q`
  as well as `?gram` (a `q` wins); the eager `update_sketch` and `step` keep
  the eigendecomposition, which is exact and needs no step count. The iteration
  is held to a residual and refuses a basis it cannot whiten: a dependent
  custom set, or a Gram too ill-conditioned for sixteen steps (a Gaussian draw
  with `k` near `P`). `step_info` gains `q`; nothing else changes shape.
- The subspace solve is eager, and runs where the sketch ran when that set
  computes eagerly: `Optim.update_jit` reads `Nx.Devices.has_kernels` and calls
  `Optim.coordinates` at the step's placement, so a GPU set minted with
  `~kernels:(module Nx_cuda)` or `(module Nx_amd)` solves with the backend's
  spectral kernel — bidiagonalization and QR past order 32 — instead of copying
  the sketched `c`, `ggn` and `gram` back to the host. A set minted without
  kernels still brings the `k`-sized matrices to the host, since it computes
  only under `Rune.jit`. The eager backend replays three to six times faster
  than the compiled Jacobi program at `k` from 32 to 128, which is why the
  solve is not compiled with it; `doc/jit-solve.md` has the measurements and
  the round trip's. No API change.
- `Optim.coordinates` is now itself traceable: the spectrum's extrema are 0-d
  tensors rather than host reads, the damping a 0-d tensor, and the two
  refusals `Nx.check`s, which raise at the call on the host and at the next
  wait on a device. Compiled, it agrees with the eager solve to `5e-12`
  relative at `k = 128`; the library does not compile it.
- The examples mint their GPU set with `~kernels` when the GPU's kernel library
  computes on it — `nx.cuda` for NVIDIA sm_89, `nx.amd` for AMD gfx12 — so the
  solve runs there, and print whether the set has eager kernels.
- `Optim.preconditioner` gains [`Pseudoinverse`]: the sketched solve weights a
  direction by `√S / (S + γ·I)` instead of `(S + γ·I)⁻¹`. A direction the sketch
  resolves poorly is attenuated rather than amplified, and one it cannot resolve
  at all contributes nothing instead of `1/γ`: the step a rank-deficient GGN
  asks for, without needing the damping to stand in for the missing rank.
- A sketch's directions hang off a subkey of the key it is given (lane `i` is
  `fold_in (fold_in key 0) i`), so a caller's own draw from that key cannot
  coincide with a lane. Before, the lanes were `fold_in key i`, and the
  minibatch key the examples derive — `fold_in state.key 0` — was exactly
  lane 0: one lane of every sketch was a function of the batch it measured,
  not a random direction. The examples now split the root into a direction
  stream and a data stream, and `Optim.directions` documents the guarantee.
  A given key draws a different subspace than it did.
- `Optim.coordinates` raises instead of returning infinities or NaNs when the
  damped spectrum is not strictly positive: a sketch with a zero GGN under a
  relative damping mode — usually a loss whose little losses were never
  marked — and an undamped singular sketch, whose inverse needs a full rank.
  `Absolute` damping with a positive value still solves a zero GGN.
- `Sofo.sse`'s shape error names `Sofo.sse`, not `Sofo.mse`.
- The linear example and the README's loop build the parameter step once with
  `Optim.update_jit`, as the API note asks, instead of calling `Optim.update`
  — which compiles it again on every iteration.
- The subspace solve is documented as the one part of a step that is eager
  rather than compiled, and the reason has moved three times. It was that an
  eigendecomposition could not be compiled; then that Raven compiles one
  (`Nx.eigh` lowers to Jacobi rotations, to `1e-15` of the host's eigenvalues)
  but that compiling it took 8.5 s for a single `k = 24` program, nearly all of
  it in one LLVM pass of one kernel — LLVM 22's loop-idiom recogniser on a
  chain of float maxima, which Raven 72044867 turns off for host kernels; then
  that it compiles in a fraction of a second but runs slower than the host's;
  and now that every eager backend carries a spectral routine of its own, which
  is the fast one — LAPACK on the host, Jacobi only up to order 32 and
  bidiagonalization past it on a GPU — and replays three to six times faster
  than the compiled program. `doc/jit-solve.md` records the measurements on
  both sides, the diagnosis, and what the change of eager side bought.
  No API change.
- Imported from `hennequin-lab/sofo-raven`.
- `Optim.directions`, `Optim.step` and `Optim.sketch_jit` take `?custom`, a
  batched set of tangents that becomes the first lanes of the sketch and is
  completed with random lanes up to `k`; `Optim.tangents` stacks a list of
  parameter-shaped tangents on the lane axis. In `sketch_jit` the custom set
  is an input of the compiled program (`Nx.Ptree.option`), so it may change
  between replays; with a fixed lane count only its values need to change.
- The direction draw caps `k` at the number of float parameters, so asking
  for more tangents than the parameter space has dimensions no longer makes
  the Gram matrix singular.
- Arrays carry their device set: `Curv.t` is `'d Curv.t`, `sketch` is
  `('p, 'd) sketch` and `Optim.step_info` is `('p, 'd) Optim.step_info`, and
  `Optim.state`'s key is a host `Nx.Rng.key`. `softmax_ce` takes float logits.
- `Optim.gram` raises on directions with no tensor leaf.
- A `Rune.vmap` around `Sofo.sketch` raises at raven 19a5d88: `Rune.lanes`
  in a tangent map that an outer map evaluates does not see the map around
  the call, a rune bug.
- A sketch must be given the uncompiled loss: a `Rune.jit`ed loss first traced
  outside a sketch keeps no marks, and its sketch has a zero GGN.
- `Optim.update_jit` is the parameter step with its compilation hoisted out of
  the call: `Rune.jit` caches per closure, so the step `Optim.update` builds
  was recompiled — kernel search included — on every iteration of a training
  loop. `Optim.update` keeps its signature and builds one per call; `update`
  and `update_jit` take `?beam ?parallel` and inherit the runtime's settings
  (`BEAM`, `PARALLEL`) instead of forcing `~beam:2 ~parallel:8`, which made a
  step cost a kernel search whose cost grows steeply with the lane count.
- An observed curvature is a captured value of the mark's custom rule, and
  rune refuses a rule that uses one the differentiation tracks. `mse` and
  `sse` now detach their weight, and `Curv.hvp` states the requirement for its
  closure: a curvature computed from the prediction must be passed through
  `Rune.detach`. Without it, `sketch_jit` raises `Rune.custom_jvp: the rule
  uses a value its own differentiation tracks` where an eager sketch quietly
  works.
