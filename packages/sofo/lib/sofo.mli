(*---------------------------------------------------------------------------
  Copyright (c) 2026 The SOFO authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Sketched second-order training.

    A {e sketch} measures a model's loss and curvature along a random
    [k]-dimensional subspace of parameter space instead of in all of it. The
    subspace is the span of [k] sampled directions Θ, held as a
    parameter-shaped structure whose every leaf stacks its [k] directions on a
    leading axis; a sketch reports the loss, the gradient contracted with Θ
    (C = Θᵀ∇c), the generalized Gauss-Newton matrix contracted on both sides
    (ΘᵀJᵀHJΘ, a [k×k] matrix), and [apply], which turns a [k]-vector back into
    a parameter-space direction. An update rule then solves a [k]-dimensional
    problem and steps along its result — the cheap part, and not this library's
    business.

    The gradient and the curvature are not obtained by differentiating a
    sketch: the loss is differentiated once, in batched forward mode along all
    [k] directions at once, and the curvature is accumulated from little losses
    the user marks with {!observe} or produces with the packaged losses
    ({!mse}, {!softmax_ce}). So a sketch costs one forward pass plus one small
    [k×k] accumulation per marked little loss.

    Three modes, one loss function — swap the enclosing driver, not the model:

    - {!val-sketch}: loss, C and the sketched GGN (the marks are collected);
    - a bare [Rune.vmap] around [Rune.jvp] over the loss: loss and C (the
      marks are inert), the composition the sketch itself drives;
    - [Rune.value_and_grad]: loss and the exact gradient (the marks are
      inert).

    Marks are inert by construction: inside a sketch, {!observe} runs a
    unit-result [Rune.custom_jvp] whose rule only the sketch's total collects,
    and under every other driver it does nothing. Marking a little loss
    therefore costs nothing outside a sketch. A mark is made when the loss is
    traced, so a sketch must be given the uncompiled loss: a [Rune.jit]ed loss
    first traced outside a sketch keeps a program without its marks, and
    sketches with a zero GGN. {!Optim.sketch_jit} compiles the loss itself.

    {[
      let loss params =
        let open Infix in
        let y = predict params x in
        Sofo.mse ~target y + sum (w * w)
      in
      let dirs = Sofo.Optim.directions params_ptree ~key ~k:32 params in
      let sk = Sofo.sketch params_ptree loss params dirs in
      (* sk.c, sk.ggn : the sketched gradient and GGN; sk.apply : sketch → params *)
    ]} *)

module Curv : sig
  (** Curvature descriptions: the Hessian of a little loss as a linear map on
      its prediction.

      A little loss l = ℓ(y) contributes the block YᵀHY to the sketched GGN,
      with H = ∂²ℓ/∂y² and Y the tangent batch of y. Descriptions therefore
      only ever need to {e apply} H to a batch of directions, which every
      constructor does in one batched pass over the lanes.

      Every constructor's linearity is what makes the batched application
      sound, and each is checked in the test suite against the Hessian
      [Rune.jacfwd' (Rune.grad' f)] of the corresponding loss [f] rather than
      against a hand-derived formula. *)

  (** The type for curvatures of predictions on the device set ['d]. *)
  type 'd t

  (** [apply c v] is H v: the curvature applied to a tangent batch [v] of the
      prediction's shape, whose leading axis holds the sketch's lanes. The
      application is linear in [v] and keeps the lane axis, so it serves a
      whole batch in one pass. *)
  val apply : 'd t -> ('a, 'b, 'd) Nx.t -> ('a, 'b, 'd) Nx.t

  (** [scale s] is H = s·I: the curvature of a mean-squared loss, and of any
      loss whose second derivative in [y] is constant. *)
  val scale : float -> 'd t

  (** [diag w] is H = diag w: the curvature of a weighted mean-squared loss, or
      of any negative log-likelihood in a natural parameterisation whose
      Hessian is diagonal. [w] is cast to the prediction's dtype. *)
  val diag : ('a, 'b, 'd) Nx.t -> 'd t

  (** [softmax_ce ~scale p] is the cross-entropy curvature, for [p = softmax y]
      over the last axis: H v = p⊙v − p (p·v), contracted per row, times
      [scale] (a loss averaged over rows contributes [1/rows]). [p] is the
      probability tensor of the little loss, so the value and the curvature it
      describes cannot disagree. *)
  val softmax_ce : ?scale:float -> ('a, 'b, 'd) Nx.t -> 'd t

  (** [hvp ~y f] describes an arbitrary curvature through its action [f] on a
      single direction of the prediction's shape; the library lifts it over the
      directions' lane axis. [f] must be linear in its argument and
      side-effect free, and [y] fixes the element type [f] is written at, so
      captured tensors need no casting. This is the escape hatch for losses
      with no structured form, and it costs one vectorized translation of [f]
      per mark. Under an enclosing [Rune.vmap] the direction [f]
      receives carries the map's batch axes, like every other curvature here:
      a shape-dependent [f] must accept them, as [Scale], [Diag] and
      [Softmax_ce] do by construction. *)
  val hvp : y:('a, 'b, 'd) Nx.t -> (('a, 'b, 'd) Nx.t -> ('a, 'b, 'd) Nx.t) -> 'd t
end

(** [observe ~y ~curv l] marks the scalar [l] as a little loss in the
    prediction [y], whose Hessian with respect to [y] is [curv]. Under a
    {!val-sketch}, the rule of a unit-result [Rune.custom_jvp] gathers [y]'s
    [k]-lane tangent batch and adds the block YᵀHY to the sketch's total; under
    any other driver the mark makes no rule, so calling this is a no-op outside
    a sketch. A mark in a [Rune.jit]ed function is made when the function is
    traced, and a call whose program was traced outside a sketch adds no
    block inside one: give {!val-sketch} the uncompiled loss.

    [l] must be a scalar computed from [y] by differentiable operations — the
    user's own arithmetic defines both the value and the tangent of the loss
    the sketch returns. A little loss that depends on several predictions may
    be observed once per prediction (the blocks add) or jointly, by marking a
    concatenation of them with a matching curvature.

    {b Law 6.} The sketch is the Gauss-Newton matrix of the returned loss
    exactly when that loss is the plain sum of its marked little losses plus
    unmarked terms, because a mark enters with weight one: a mean or a scale
    the caller applies to a marked little loss reaches the loss and C but not
    the block. A mean over steps or trials therefore belongs inside each little
    loss — scale its value and curvature — not on a sum of them.

    {b Inside [Rune.vmap].} Everything the mapped function performs happens
    once, on physically batched tensors: a mark inside the caller's own map
    carries one little loss per mapped element, and the block contracts over
    every element of the packed prediction, so it accounts for the batch's
    contribution whatever reduction the caller applies outside. A mean over
    the map's axis is again a factor of [M] the block does not see; scale the
    little loss and the map's outputs instead. *)
val observe : y:('a, 'b, 'd) Nx.t -> curv:'d Curv.t -> ('a, 'b, 'd) Nx.t -> unit

(** [mse ?w ~target y] is the mean weighted squared error
    [mean (w * (y - target)²)], marked with its exact curvature
    (H = diag (2 w / numel y), or [2 / numel y] times the identity without
    weights), and returned as a scalar to accumulate into the loss. *)
val mse
  :  ?w:('a, 'b, 'd) Nx.t
  -> target:('a, 'b, 'd) Nx.t
  -> ('a, 'b, 'd) Nx.t
  -> ('a, 'b, 'd) Nx.t

(** [sse ?w ~target y] is the sum (optionally weighted) squared error
    [sse (w * (y - target)²)], marked with its exact curvature
    (H = diag (2 w), or [2] times the identity without weights),
    and returned as a scalar to accumulate into the loss. *)
val sse
  :  ?w:('a, 'b, 'd) Nx.t
  -> target:('a, 'b, 'd) Nx.t
  -> ('a, 'b, 'd) Nx.t
  -> ('a, 'b, 'd) Nx.t

(** [softmax_ce y labels] is the cross entropy of the last axis of [y] against
    class indices [labels] — which have [y]'s shape without its last axis —
    averaged over the leading axes, observed with its exact curvature
    ([diag p − p pᵀ] per row, divided by the number of rows) and returned as a
    scalar. Labels must lie in [\[0, num_classes)]; the checked cases are the
    user's to validate up front. *)
val softmax_ce : (float, 'b, 'd) Nx.t -> 'd Nx.int64_t -> (float, 'b, 'd) Nx.t

(** A sketch's results, on the parameters' device set ['d]. *)
type ('p, 'd) sketch =
  { k : int
    (** The number of directions the sketch spans, at most the number of
        float parameters. *)
  ; loss : 'd Nx.float64_t (** The primal total loss, as a float64 scalar. *)
  ; c : 'd Nx.float64_t
    (** C = Θᵀ∇c, shape [k]: the gradient sketched onto the sampled
        directions. *)
  ; ggn : 'd Nx.float64_t
    (** The sketched generalized Gauss-Newton matrix ΘᵀJᵀHJΘ, shape [k;k].
        Blocks are accumulated in float64 and the result symmetrized. *)
  ; dirs : 'p
    (** Θ, the directions the sketch was measured along: one [k]-lane batch
        per float leaf, and zero lanes where no direction can be drawn. They
        are in whatever basis the draw produced, which {!Optim.coordinates}
        whitens rather than assumes away. *)
  ; apply : 'd Nx.float64_t -> 'p
    (** [apply z] is the parameter-space direction Θz for [z : [k]], each
        leaf in its parameter's dtype. *)
  }

(** [sketch structure loss params dirs] sketches [loss] at [params] along the
    directions [dirs]. [structure] is the parameter structure, the
    `Nx.Ptree.instantiate` of the record's module, and [dirs] is a parameter
    structure whose float leaves stack [k] directions on a leading axis;
    {!Optim.val-directions} draws them from a key, and any other sampler returning
    the same structure serves.

    [loss] must return a scalar — it is the whole objective, including any
    terms the user accumulates but does not mark. Little losses are marked
    with {!observe} or produced by {!mse}/{!softmax_ce}, and every term that
    contributes to the loss should be marked, or the sketch's curvature will
    only cover the marked ones (law 6, see {!observe}).

    The same loss function runs under the other drivers without changing: the
    marks are inert to `Rune.value_and_grad` and to a bare [Rune.vmap] around
    [Rune.jvp] (the composition this function drives). A [Rune.scan] inside
    the loss is threaded by the total's scope, so a per-step mark fires for
    every step and a compiled sketch keeps the scan a loop; a [Rune.vmap]
    inside the loss batches the trials, while a `Rune.vmap` *around* [sketch]
    is a batch of sketches, one per mapped parameter tree, each along its own
    lanes.

    Raises [Invalid_argument] if [dirs] have no tensor leaf, if the number of
    lanes [k] is less than 1, or if [loss] does not return a scalar. *)
val sketch
  :  ('p, 'd) Nx.Ptree.t
  -> ('p -> ('c, 'e, 'd) Nx.t)
  -> 'p
  -> 'p
  -> ('p, 'd) sketch

(** {1 The optimizer: Algorithm 1's update}

    {!val-sketch} measures; this turns a measurement into a step. It is the whole
    of SOFO beyond the sketching — the damped subspace solve and the parameter
    update — and it is deliberately small: everything expensive or
    differentiable belongs to the sketch.

    A training loop builds {!Optim.step_jit} once outside the loop and calls it
    on each iteration:

    {[
      let step = Sofo.Optim.step_jit ~k Params.ptree Aux.ptree loss in
      let params, state, sk = step ~lr ~damping ~aux state params
    ]}

    Internally, the sketching half and the final parameter shift compile under
    [Rune.jit], while the [k×k] whitening (Cholesky) and eigendecomposition
    ([Nx.eigh]) run eagerly in between — on the parameters' device when that
    device set computes eagerly ({!Nx.Devices.has_kernels}), and on the host
    otherwise (see [doc/jit-solve.md]). The user chooses neither backend nor
    solver mode.

    The state is only the direction stream — a key carried as a tensor, so it
    rides the compiled step as an ordinary input leaf and one compilation
    serves the whole run — and an iteration counter. Directions are drawn
    inside the compiled step, from that key, so every replay starts from a fresh
    random subspace without a retrace. {!Optim.step_jit} and {!Optim.val-step}
    consume that state and return its successor with the new parameters, so the
    stream and the parameters advance together and a loop cannot replay the
    subspace it just measured. Use {!Optim.sketch_jit} and {!Optim.update_jit}
    separately when you need to inspect a sketch before choosing [lr] or
    [damping], or {!Optim.val-step} for a single uncompiled iteration.

    The [Aux] tree holds the loss's non-parameter inputs: the batch, a schedule
    value, whatever the caller has that the parameters do not. It is not
    differentiated and the update does not move it, so a new batch is a new
    input to a program already compiled. A loss that reads nothing but the
    parameters writes its aux tree as [Nx.Ptree.unit] and is called with
    [~aux:()]. *)

module Optim : sig
  (** {2 State} *)

  type state =
    { key : Nx.host Nx.Rng.key (** The stream the directions Θ are drawn from. *)
    ; step : int (** Iterations completed. *)
    }

  (** [init ?key ()] is a fresh state: step 0, and [key] as the stream's root,
      or a subkey of the ambient `Nx.Rng` scope when [key] is omitted. The
      whole run follows from this key. *)
  val init : ?key:Nx.host Nx.Rng.key -> unit -> state

  (** [next st] is the state of the iteration after [st]: the counter advances
      and the key becomes the subkey the counter indexes, so no two steps share
      a direction draw. {!val-step}, {!step_jit} and {!update_jit} advance the
      state themselves and hand it back; this is for a loop that draws sketches
      without updating — a first-order control, or a run that only measures. *)
  val next : state -> state

  (** {2 Directions} *)

  (** [tangents structure ts] is a direction tree whose lane [i] is the
      parameter-shaped tangent [List.nth ts i], each leaf stacked on a new
      leading axis. [structure] is the parameter structure. The first tangent
      fixes each leaf's dtype; a later leaf of another float dtype is cast to
      it, as [Nx.stack] requires.

      This is the constructor for the [~custom] argument of {!val-directions},
      {!val-step} and {!sketch_jit}. A custom tangent is one parameter-shaped
      direction, not a lane of one; [tangents] puts the list on the lane axis
      the sketch expects.

      Raises [Invalid_argument] if [ts] is empty or if their leaves do not
      have the same shapes. *)
  val tangents : ('p, 'd) Nx.Ptree.t -> 'p list -> 'p

  (** [directions structure ?key ?custom ~k params] is Θ: [k] tangent lanes,
      completed from [custom] when one is supplied. Without [custom] every
      lane is standard-normal, and the draw is the pure function of [key] (or
      of the ambient scope when [key] is omitted) it always was. [structure]
      is the parameter structure. Each batch lies whole on its leaf's
      devices.

      The draw hangs off a subkey of [key] — lane [i]'s key is
      [Nx.Rng.fold_in (Nx.Rng.fold_in key 0) i] — so a caller may derive keys
      of its own from [key] without drawing a lane: the minibatch of the
      examples is [Nx.Rng.fold_in key c] for some [c], and that is never a
      direction the sketch already spent. Give the sketch and the data the
      same root and their draws stay independent.

      [custom] is a batched parameter tree, typically built by {!tangents}:
      its [m] lanes become lanes [0 .. m-1] of the result, and [k - m] random
      lanes follow. With [m = k] no random lane is drawn. Custom lanes are
      kept as supplied — the sketch whitens the whole basis, so their scale
      does not matter — and must be linearly independent for the whitening to
      see a full-rank subspace. A leaf that cannot carry a direction gets [k]
      zero lanes.

      [k] is capped at the number of float parameters in [params]: more lanes
      than the parameter space has dimensions would make the Gram matrix
      singular, so the draw spans at most that many lanes. The cap applies to
      the completed total, custom lanes included.

      Raises [Invalid_argument] if [custom] has more lanes than the capped
      [k], if its float leaves disagree on the number of lanes, or if a leaf
      is not the corresponding parameter leaf with a lane axis in front. *)
  val directions
    :  ('p, 'd) Nx.Ptree.t
    -> ?key:'d Nx.Rng.key
    -> ?custom:'p
    -> k:int
    -> 'p
    -> 'p

  (** [apply structure ~k thetas z] is Θz: the parameter-space direction the
      sketch coordinates [z] denote, each leaf in its parameter's dtype.
      [structure] is the parameter structure. {!val-sketch} returns the same
      function as the [apply] field of its record; this one takes the
      directions as a value, because a compiled step cannot return a closure. *)
  val apply : ('p, 'd) Nx.Ptree.t -> k:int -> 'p -> 'd Nx.float64_t -> 'p

  (** [gram structure ~k thetas] is ΘᵀΘ — [VᵀV] for [V] the [P×k] matrix of a
      tangent batch's components — accumulated leaf by leaf rather than over a
      materialized matrix. [structure] is the parameter structure. It is the
      matrix {!coordinates} takes the inverse square root of when it whitens,
      so it is also how a caller checks or reuses the conditioning of a drawn
      subspace. Float64 whoever the leaves are; a leaf that cannot carry a
      direction contributes nothing.

      Raises [Invalid_argument] if [thetas] has no tensor leaf. *)
  val gram : ('p, 'd) Nx.Ptree.t -> k:int -> 'p -> 'd Nx.float64_t

  (** {2 The update} *)

  (** The damping mode: how the [γ] of [(S + γ·I)⁻¹] is chosen from the
      sketch's singular values.

      - [`Absolute λ] adds [λ] itself;
      - [`Relative_from_top λ] adds [λ·s_max] — Algorithm 1's [λ·s_max], and
        the default, [`Relative_from_top 1e-6];
      - [`Relative_from_bottom λ] adds [λ·s_min].

      The relative modes are what make [λ] dimensionless: the scale of G̃
      depends on how the loss reduces — a mean over a batch of 32 and one over
      512 differ by an order of magnitude — so an absolute [λ] does not
      transfer between tasks. They are relative to the [s_max] and [s_min] of
      the {e whitened} G̃ (see {!coordinates}), so they are statements about
      the curvature of the sampled subspace rather than about the draw that
      happened to span it: a draw whose directions are 10× longer would
      otherwise lift its own damping. Damping from the top lifts every
      direction in proportion to the largest curvature; damping from the
      bottom lifts only what is barely resolved, and so needs a full-rank
      sketch: with [s_min = 0] there is nothing to be relative to, and
      {!coordinates} raises rather than dividing by it. Damping from the top
      needs the other end: [λ·s_max] is zero when the sketch has no curvature
      at all, which is how a loss with no marks presents itself, and
      {!coordinates} names that case too. *)
  type damping =
    [ `Absolute of float
    | `Relative_from_top of float
    | `Relative_from_bottom of float
    ]

  (** How the damped spectrum is inverted.

      - [`Inverse] is Algorithm 1's [(S + γ·I)⁻¹]: the exact Newton step inside
        the sketched subspace;
      - [`Pseudoinverse] is [sqrt(S) / (S + γ·I)]: what a pseudoinversion of the GGN
        prescribes. Use this when you know your GGN is rank deficient.
      - [`Inverse_sqrt] is [(S + γ·I)^{-1/2}], which caps what a direction the
        sketch resolves poorly can contribute and gives the step a square-root
        scaling — closer to a normalized-gradient step than to a Newton one,
        and usually wanting a larger [lr]. *)
  type preconditioner =
    [ `Inverse
    | `Pseudoinverse
    | `Inverse_sqrt
    ]

  (** [coordinates ?damping ?preconditioner ?gram ggn c] is the damped sketched
      solve [U (S + γ·I)^{-p} Uᵀ c] of the sketched normal equations
      [ggn·z = c], from the eigendecomposition [ggn = U S Uᵀ] of the
      symmetric [ggn], which is its SVD — Algorithm 1, lines 10–12 — with [γ]
      from [damping] and [p] from [preconditioner] (default [`Inverse]).
      The solve is eager and O(k³), and it is the one place the library needs a
      factorization.

      [gram] is the directions' Gram matrix ({!val-gram}), and it whitens the
      problem first via Cholesky ([ΘᵀΘ = L Lᵀ], [Q = L⁻¹]):
      [ggn ← Q ggn Qᵀ] and [c ← Q c] before the damping and the inversion, and
      the result comes back through [Qᵀ]. The solve is a statement about the
      subspace the directions span, and it is basis-independent only once the
      basis is orthonormal — which is also what makes the [s_max] and [s_min]
      that {!damping} is relative to properties of the curvature rather than of
      the draw. Omit [gram] to solve in the sketch's own basis.

      {b Note.} It computes wherever its arguments lie, eagerly, and that is
      what the library wants: an eager backend's spectral routine is the fast
      one — LAPACK on the host, blocked routines on a GPU — whereas the same
      function traced under [Rune.jit] lowers to Jacobi rotations, orders of
      magnitude slower at [k = 512] (see [doc/jit-solve.md]). It takes
      arguments on a set with kernels, {!Nx.Devices.has_kernels}; a device set
      without them computes only under the compiler, so {!update_jit} and
      {!step_jit} bring the [k]-sized numbers to the host first and solve there.

      Raises [Invalid_argument] for [`Relative_from_bottom] on a sketch whose
      smallest singular value is 0, and for a [gram] that is rank-deficient:
      [k] orthonormal directions do not fit in what fewer than [k] parameters
      span. It also raises, rather than returning infinities or NaNs, when the
      damped spectrum is not strictly positive: a sketch with a zero GGN under
      a relative mode (nothing to be relative to — usually a loss whose little
      losses were not marked) and an undamped singular one, whose inverse needs
      a full-rank sketch. *)
  val coordinates
    :  ?damping:damping
    -> ?preconditioner:preconditioner
    -> ?gram:'d Nx.float64_t
    -> 'd Nx.float64_t
    -> 'd Nx.float64_t
    -> 'd Nx.float64_t

  (** [update_sketch structure ~lr ?damping ?preconditioner sk params] is one
      SOFO step on an eager sketch: [θ ← θ − η·Θ U (S + λ·s_max I)⁻¹ Vᵀ C],
      from the sketch [sk] measured at [params]. [structure] is the parameter
      structure. [lr] defaults to [1.0], which together with no damping is the
      exact Newton step inside the sketched subspace.

      The solve is {!coordinates} with the sketch's own directions: the Gram of
      [sk.dirs] whitens it, so the damping is relative to the curvature of the
      subspace and the parameter step is [Θ (Qᵀ z)] — the coordinates
      {!val-apply} contracts are the whitened solve brought back to the drawn
      basis. Use {!val-step} to draw the directions and sketch as well, and
      {!step_jit} for a compiled training loop. *)
  val update_sketch
    :  ('p, 'd) Nx.Ptree.t
    -> ?lr:float
    -> ?damping:damping
    -> ?preconditioner:preconditioner
    -> ('p, 'd) sketch
    -> 'p
    -> 'p

  (** {2 One eager step} *)

  (** [step structure ~k ~lr ?damping ?preconditioner ?custom st ~loss ~params]
      sketches [loss] at [params] along directions drawn from [st]'s key,
      applies the update, and returns the new parameters, the next state and the
      sketch — the loss, C and G̃, for logging. [structure] is the parameter
      structure. [custom] is passed to {!val-directions}, as is the cap on [k],
      so an eager loop may replace the custom set at every iteration. One call
      is one training iteration, eager end to end; use {!step_jit} for a
      compiled training loop. *)
  val step
    :  ('p, 'd) Nx.Ptree.t
    -> k:int
    -> lr:float
    -> ?damping:damping
    -> ?preconditioner:preconditioner
    -> ?custom:'p
    -> state
    -> loss:('p -> ('c, 'e, 'd) Nx.t)
    -> params:'p
    -> 'p * state * ('p, 'd) sketch

  (** {2 The compiled loop}

      {!step_jit} builds a compiled SOFO step once outside a training loop:

      {[
      let step = Sofo.Optim.step_jit ~k Params.ptree Aux.ptree loss in
      let params, state, sk = step ~lr ~damping ~aux state params
      ]}

      The sketching half ({!sketch_jit}) and the parameter shift compile under
      [Rune.jit] once on first call and replay on every later iteration, while
      the [k×k] whitening and eigendecomposition run eagerly in between — on the
      parameters' device when {!Nx.Devices.has_kernels} holds, and on the host
      otherwise.

      When a loop needs to inspect [loss], [c], or [ggn] before choosing [lr] or
      [damping], build {!sketch_jit} and {!update_jit} separately instead. *)

  type ('p, 'd) step_info =
    { loss : 'd Nx.float64_t (** The primal total, as a scalar. *)
    ; c : 'd Nx.float64_t (** C = Θᵀ∇c, shape [k]. *)
    ; ggn : 'd Nx.float64_t (** ΘᵀJᵀHJΘ, shape [k;k]. *)
    ; gram : 'd Nx.float64_t (** ΘᵀΘ, shape [k;k]: {!val-gram} of [dirs]. *)
    ; dirs : 'p (** Θ, the directions the sketch was measured along. *)
    }

  (** [step_jit ?beam ?parallel ~k structure aux_structure loss] is a compiled
      SOFO step function that takes [?lr] (default [1.0]), [?damping],
      [?preconditioner], [?custom], [~aux], [state], and [params], and returns
      [(params', state', sketch)].

      The device placement is inferred from [params], which must carry at least
      one tensor leaf. [loss] takes [params] and [aux], in that order. *)
  val step_jit
    :  ?beam:int
    -> ?parallel:int
    -> k:int
    -> ('p, 'd) Nx.Ptree.t
    -> ('aux, 'd) Nx.Ptree.t
    -> ('p -> 'aux -> ('a, 'b, 'd) Nx.t)
    -> ?lr:float
    -> ?damping:damping
    -> ?preconditioner:preconditioner
    -> ?custom:'p
    -> aux:'aux
    -> state
    -> 'p
    -> 'p * state * ('p, 'd) sketch

  (** [sketch_jit ?beam ?parallel ~k structure aux_structure loss] draws Θ from
      [key], sketches [loss] at [params] with [aux], and returns the
      measurements together with the directions and their Gram matrix. It
      compiles under [Rune.jit] on its first call and replays on every later
      one.

      [loss] takes the parameters and the aux, in that order. The device
      placement for [key] is inferred from [params], and [aux] and [custom] are
      expected to lie on the same device set.

      The returned function takes [custom] as an optional input, whose
      signature carries [Nx.Ptree.option structure] so [custom] may change
      between calls. Changing only the values of a [Some] set with the same
      lane count and leaf shapes replays the compiled program; switching
      [None]/[Some] or changing [m] traces a new program once. [k] is capped at
      the number of float parameters, as {!val-directions} describes. *)
  val sketch_jit
    :  ?beam:int
    -> ?parallel:int
    -> k:int
    -> ('p, 'd) Nx.Ptree.t
    -> ('aux, 'd) Nx.Ptree.t
    -> ('p -> 'aux -> ('a, 'b, 'd) Nx.t)
    -> key:Nx.host Nx.Rng.key
    -> aux:'aux
    -> ?custom:'p
    -> 'p
    -> ('p, 'd) step_info

  (** [update_jit ?beam ?parallel structure] builds the compiled parameter
      shift once and returns a function that whitens [out.gram] by Cholesky,
      solves the whitened [out.ggn] eagerly, applies the compiled shift to
      [params], and advances [state].

      [Rune.jit] keeps its program per closure, so build this once outside the
      training loop. The eager solve runs on [params]'s device set when
      {!Nx.Devices.has_kernels} holds, and on the host otherwise. *)
  val update_jit
    :  ?beam:int
    -> ?parallel:int
    -> ('p, 'd) Nx.Ptree.t
    -> ?lr:float
    -> ?damping:damping
    -> ?preconditioner:preconditioner
    -> state
    -> 'p
    -> ('p, 'd) step_info
    -> 'p * state
end
