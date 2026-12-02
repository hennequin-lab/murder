(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Differentiable environment steps and horizon scans.

    {!Env.val-step} runs the compiled {!Step.run} and closes over its
    parameters, which makes it fast in a host loop and opaque to
    differentiation. This module expresses the same episode semantics —
    {!Spec.frame_skip} physics substeps, first-terminating-substep sparse
    reward, once-per-step dense shaping, timestep budget, finiteness guard, and
    episode absorption or auto-reset — over {!Step.val-step} with 0/1 masks and
    explicit tensor arguments. Nothing reads the host and nothing calls
    [Rune.jit], so every function below composes with [Rune.scan], [Rune.vmap],
    [Rune.jit], [Rune.grad] and [Rune.jvp] on any device set.

    {b Domain of the derivative.} Within a fixed active contact set and inside
    the actuator bounds, the transition is smooth; {!Vec2.normalize} regularises
    zero relative velocities inside [|v| < ]{!Vec2.normalize_eps}, and
    {!Vec2.norm} has zero derivative at the origin. Contact events — a manifold
    switching on or off, a separating-axis or incident-face tie, a friction or
    joint-limit clamp, and the motor's freewheel gate at exact zero drive —
    have piecewise-constant selectors whose derivative is zero across the
    boundary.

    {b Joint policy-environment scans.} {!val-step} steps one environment carry
    so a caller can pair it with any recurrent policy state inside a single
    [Rune.scan]; {!scan} packages that joint loop and hands each step's
    {!Outcome.t} — including the smooth 2-vector {!Outcome.t.goal_offset} and
    active actuator {!Outcome.t.effort} — to a per-step objective:

    {[
    let (_final, _h_last), losses =
      Rollout.scan
        spec
        ~action:`Continuous
        ~horizon:64
        ~carry:Nx.Ptree.tensor
        ~out:Nx.Ptree.tensor
        ~policy:(fun state h -> Rnn.step theta h (Observation.flat spec state))
        ~f:(fun out action ->
          let open Nx.Infix in
          let goal = Nx.sum (Nx.square out.Rollout.Outcome.goal_offset) in
          let ctrl = Nx.sum (Nx.square (Action.channels `Continuous spec action)) in
          out.alive * (goal + (ctrl *$ 1e-2)))
        params
        state0
        h0
    in
    Nx.sum losses
    ]} *)

(** {1:carry Episode carry} *)

module Carry : sig
  (** The running state of an episode inside a scan.

      In single-episode mode (no [~reset]), [alive] starts at [1.] and drops to
      [0.] after the first step whose [done_] fires; subsequent steps freeze
      [state], [returns], [length], [solved] and [goal_distance] so a
      fixed-horizon scan reproduces variable-length episode totals without a
      host branch. *)

  type ('a, 'd) t =
    { state : ('a, 'd) State.t (** Current world state (frozen once [alive = 0.]). *)
    ; alive : 'a (** 0-d: [1.] while the episode is running, [0.] once ended. *)
    ; returns : 'a (** 0-d: accumulated episode return over alive steps. *)
    ; length : 'a (** 0-d: environment steps taken while alive. *)
    ; solved : 'a (** 0-d: [1.] if any alive step solved the level, [0.] else. *)
    ; goal_distance : 'a
      (** 0-d: {!Reward.t.distance} of the latest alive step, or the initial
          centroid distance before step 0. *)
    }
  [@@deriving ptree]

  (** The type for an episode carry whose numbers are ['s] on device set ['d]. *)
  type ('s, 'd) c = ((float, 's, 'd) Nx.t, 'd) t

  (** [ptree ()] describes a {!c} to [Rune.scan], [Rune.vmap] and [Rune.jit]. *)
  val ptree : unit -> (((float, 's, 'd) Nx.t, 'd) t, 'd) Nx.Ptree.t

  (** [cast dtype c] is [c] with its float leaves cast to [dtype]. *)
  val cast : (float, 's2) Nx.dtype -> ('s, 'd) c -> ('s2, 'd) c

  (** [place p c] is [c] placed on [p]. *)
  val place : 'e Nx.Placement.t -> ('s, 'd) c -> ('s, 'e) c
end

(** {1:outcome Per-step outcomes} *)

module Outcome : sig
  (** Quantities emitted by one environment step, for return accounting and
      smooth per-step training objectives. *)

  type ('a, 'd) t =
    { reward : 'a
      (** 0-d: shaped environment reward earned on this step while [alive],
          [0.] on post-termination steps. *)
    ; done_ : 'a
      (** 0-d: [1.] on the step that ends the episode, [0.] before and after
          (in [~reset] mode, [1.] on every episode boundary). *)
    ; alive : 'a
      (** 0-d: [1.] on every step belonging to the episode (its terminal step
          included), [0.] on padded steps after termination. *)
    ; solved : 'a
      (** 0-d: [1.] when this alive step touches the goal without a hazard,
          [0.] otherwise. *)
    ; distance : 'a
      (** 0-d: centroid goal distance after the step (frozen at the terminal
          distance once ended). *)
    ; goal_offset : 'a
      (** [[2]]: mean [pos_agent - pos_goal] after the step ({!Reward.goal_offset}),
          frozen at the terminal offset once ended. Linear in positions, so a
          squared loss on it has full 2-D curvature. *)
    ; effort : 'a
      (** [[J + T]]: active controllable motor and thruster drives applied on
          this step ({!Action.effort}), zeroed on post-termination steps. *)
    }
  [@@deriving ptree]

  (** The type for a step outcome whose numbers are ['s] on device set ['d]. *)
  type ('s, 'd) o = ((float, 's, 'd) Nx.t, 'd) t

  (** [ptree ()] describes an {!o} to [Rune.scan], [Rune.vmap] and [Rune.jit]. *)
  val ptree : unit -> (((float, 's, 'd) Nx.t, 'd) t, 'd) Nx.Ptree.t

  (** [cast dtype o] is [o] with its float leaves cast to [dtype]. *)
  val cast : (float, 's2) Nx.dtype -> ('s, 'd) o -> ('s2, 'd) o

  (** [place p o] is [o] placed on [p]. *)
  val place : 'e Nx.Placement.t -> ('s, 'd) o -> ('s, 'e) o
end

(** {1:steps Stepping} *)

(** [init ?pairing spec state] is the initial {!Carry.c} at [state]: [alive = 1.],
    [returns = 0.], [length = 0.], [solved = 0.], and [goal_distance] equal to
    [Reward.distance ?pairing spec state]. *)
val init : ?pairing:Pairing.t -> Spec.t -> ('s, 'd) State.s -> ('s, 'd) Carry.c

(** [step_control ?config ?pairing ?reset spec params carry control] advances
    [carry] by {!Spec.frame_skip} physics substeps under the actuator [control],
    using {!Step.val-step}.

    Without [reset], the first terminating step drops [carry.alive] to [0.] and
    freezes subsequent states and totals. With [~reset:fresh], [carry.alive]
    stays [1.] and a terminating step replaces the returned state with [fresh],
    reproducing {!Env.val-step}'s auto-reset on a fixed or per-lane initial
    state. *)
val step_control
  :  ?config:Step.config
  -> ?pairing:Pairing.t
  -> ?reset:('s, 'd) State.s
  -> Spec.t
  -> ('s, 'd) Params.p
  -> ('s, 'd) Carry.c
  -> ('s, 'd) Action.c
  -> ('s, 'd) Carry.c * ('s, 'd) Outcome.o

(** [step ?config ?pairing ?reset spec ~action params carry act] decodes [act]
    with [Action.process action spec carry.state act] and calls
    {!step_control}. *)
val step
  :  ?config:Step.config
  -> ?pairing:Pairing.t
  -> ?reset:('s, 'd) State.s
  -> Spec.t
  -> action:Action.kind
  -> ('s, 'd) Params.p
  -> ('s, 'd) Carry.c
  -> (float, 's, 'd) Nx.t
  -> ('s, 'd) Carry.c * ('s, 'd) Outcome.o

(** {1:scans Horizon scans} *)

(** [actions ?config ?pairing ?remat ?reset spec ~action params state0 acts]
    rolls out the action sequence [acts] (leading axis [horizon >= 1]) from
    [init spec state0] in a single [Rune.scan], returning the final carry and
    the stacked per-step outcomes (each field gaining a leading [horizon]
    axis).

    With [~remat:true] (default [false]), each environment step is wrapped in
    [Rune.remat] so reverse-mode differentiation recomputes a step's physics
    substeps instead of retaining their intermediate sweeps across [horizon].

    Raises [Invalid_argument] if the leading axis of [acts] has length [0]. *)
val actions
  :  ?config:Step.config
  -> ?pairing:Pairing.t
  -> ?remat:bool
  -> ?reset:('s, 'd) State.s
  -> Spec.t
  -> action:Action.kind
  -> ('s, 'd) Params.p
  -> ('s, 'd) State.s
  -> (float, 's, 'd) Nx.t
  -> ('s, 'd) Carry.c * ('s, 'd) Outcome.o

(** [scan ?config ?pairing ?remat ?reset spec ~action ~horizon ~carry ~out ~policy ~f params state0 init_policy] steps the environment and a policy
    with state ['c] together in one [Rune.scan] of length [horizon >= 1]:

    - [policy state c] computes the next policy carry and an action in
      [action]'s space from the current world [state];
    - {!val-step} advances the environment carry under [params] and that action;
    - [f outcome act] computes the per-step output of structure [out] (for
      example a scalar loss marked with [Sofo.mse], or [outcome] itself),
      stacked along a leading [horizon] axis by the scan.

    When [~remat:true] (default [false]), only the environment step is wrapped
    in [Rune.remat]; [policy] and [f] run outside it so differentiation marks
    inside [f] (such as [Sofo.observe]) remain visible to an enclosing sketch.

    Raises [Invalid_argument] if [horizon < 1]. *)
val scan
  :  ?config:Step.config
  -> ?pairing:Pairing.t
  -> ?remat:bool
  -> ?reset:('s, 'd) State.s
  -> Spec.t
  -> action:Action.kind
  -> horizon:int
  -> carry:('c, 'd) Nx.Ptree.t
  -> out:('y, 'd) Nx.Ptree.t
  -> policy:(('s, 'd) State.s -> 'c -> 'c * (float, 's, 'd) Nx.t)
  -> f:(('s, 'd) Outcome.o -> (float, 's, 'd) Nx.t -> 'y)
  -> ('s, 'd) Params.p
  -> ('s, 'd) State.s
  -> 'c
  -> (('s, 'd) Carry.c * 'c) * 'y
