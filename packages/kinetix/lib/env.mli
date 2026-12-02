(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The environment: an episode over a level.

    An environment is a world, a task and a way to start again. It takes an
    action, steps the physics {!Spec.frame_skip} times, and returns an
    observation, a reward, a flag and a summary — the interface every learner
    in the lab already speaks.

    {b The episode.} One environment step is:

    {v
      for k = 1 .. frame_skip:
        state := Step.run state (Action.process action)
        (r_k, info_k) := Reward.sparse state        -- the contacts of that substep
        if r_k <> 0 then the episode is over
      reward := the reward of the first terminating substep, else their sum
      done   := some substep ended | the state is not finite | timestep >= max_timesteps
      reward := reward + Reward.dense            -- once per step, from the distance
      timestep := timestep + 1
    v}

    Three consequences of that shape, all inherited from the reference and all
    deliberate:

    - the reward is the *first* terminal substep's and not the sum of the
      window, so a goal reached at substep one of two is not discounted by the
      substep after it;
    - the dense term is added once per environment step, from the distance at
      the end of the window, so the shaping does not depend on
      {!Spec.frame_skip};
    - a non-finite state ends the episode rather than being stepped, which is
      what keeps one diverged lane of a batch from poisoning the rest.

    {b Auto-reset.} With auto-reset on — the default — a terminal step returns
    the *next* episode's observation and state, as a gymnax environment does.
    The reward, the flag and the summary still describe the step that ended, so
    a learner can use them; only the observation and the state are the future.
    The reset function is called on every step regardless, because a traced
    program cannot skip work; the step is selected between its result and the
    stepped state. With auto-reset off, a terminal step returns the terminal
    state and a caller resets when it wants to.

    {b Batching and differentiation.} {!val-step} runs the compiled {!Step.run}
    built by {!make}, so it is fast in host loops and is not differentiable.
    For a traced, differentiable, batched or compiled episode — including a
    joint [Rune.scan] that steps an environment carry and a recurrent policy
    together — use {!Rollout}, which takes the parameters, state and action as
    explicit arguments and runs {!Step.val-step} with the same episode
    semantics as 0/1 masks. *)

type ('s, 'd) t

(** [make] is the only constructor, and every argument is needed. *)
val make
  :  ?auto_reset:bool
  -> Spec.t
  -> params:('s, 'd) Params.p
  -> action:Action.kind
  -> observation:Observation.kind
  -> reset:('d Nx.Rng.key -> ('s, 'd) State.s)
  -> unit
  -> ('s, 'd) t
(** [make ?auto_reset spec ~params ~action ~observation ~reset ()] is the
    environment of [spec] at [params].

    [reset] is a pure function of a key to a state at this capacity. It is
    called on every environment step, and its result is used only when the step
    ended, so a deterministic reset ([fun _ -> l.state]) is a fixed level and a
    sampler is a distribution over levels. [action] and [observation] are the
    encodings {!Action} and {!Observation} describe; they are part of the
    environment's identity because they decide the shapes of what it returns.

    [auto_reset] defaults to [true]. *)

val spec : ('s, 'd) t -> Spec.t
val params : ('s, 'd) t -> ('s, 'd) Params.p
val action_kind : ('s, 'd) t -> Action.kind
val observation_kind : ('s, 'd) t -> Observation.kind

(** Accessors. They exist so a caller does not have to keep the arguments it
    made the environment with. *)
val auto_reset : ('s, 'd) t -> bool

(** {1:steps Steps} *)

module Result : sig
  (** What one environment step returns. *)

  type ('s, 'd) t =
    { observation : ('s, 'd) Observation.v
    ; state : ('s, 'd) State.s
    ; reward : (float, 's, 'd) Nx.t
    ; done_ : (float, 's, 'd) Nx.t
    ; info : ('s, 'd) Reward.i
    }
end

(** [reset t key] is the first observation of an episode and the state it came
    from. The timestep is zero and the last distance is the [−1] sentinel, so
    the first step adds no shaping. *)
val reset : ('s, 'd) t -> 'd Nx.Rng.key -> ('s, 'd) Observation.v * ('s, 'd) State.s

(** [step t key state action] is one environment step: [state] advanced by
    {!Spec.frame_skip} physics steps under [action], which is a raw action in
    the environment's encoding — {!Action.space} says what shape. [key] is used
    only if the step ends and auto-reset is on.

    The observation is the observation of the returned state, so with auto-reset
    on it is the next episode's first observation and with it off it is the
    terminal one. *)
val step
  :  ('s, 'd) t
  -> 'd Nx.Rng.key
  -> ('s, 'd) State.s
  -> (float, 's, 'd) Nx.t
  -> ('s, 'd) Result.t

(** [rollout t key state actions] is one result per action, from [state],
    stepping the environment. The keys diverge deterministically from [key], so
    a rollout of a fixed action sequence is reproducible.

    It is {!Rune.scan}'s binding in a loop over a host array: a caller that
    wants the whole program compiled into one graph builds the scan itself
    ([doc/plan.md] §M4). It materialises every result, which is what an
    evaluation wants and what a training loop does not. *)
val rollout
  :  ('s, 'd) t
  -> 'd Nx.Rng.key
  -> ('s, 'd) State.s
  -> (float, 's, 'd) Nx.t array
  -> ('s, 'd) Result.t array

(** {1:resets Reset functions} *)

module Reset : sig
  (** The reset functions an experiment needs, so that the common ones are not
      written twice. *)

  type ('s, 'd) t = 'd Nx.Rng.key -> ('s, 'd) State.s

  (** [fixed s] ignores its key and returns [s], a copy. It is how an
      evaluation runs one level twenty times. *)
  val fixed : ('s, 'd) State.s -> ('s, 'd) t

  (** [of_level l] is [fixed l.state], with the level's parameters ignored: the
      environment's parameters win, so a suite of levels runs at one timestep.

      The level must already be at the environment's capacity; {!Level_io.expand}
      is how one gets there. *)
  val of_level : ('s, 'd) Level.lvl -> ('s, 'd) t

  (** [sample s] draws a fresh level from [s] on every reset, which is what a
      training run on random levels does. *)
  val sample : Sample.t -> (Nx.float32_elt, 'd) t

  (** [cycle levels] returns them in turn, using the key's first word as the
      index. A key is drawn fresh every step, so the sequence is random rather
      than a cycle in order; it is the reset a "random level from this fixed
      set" baseline wants. *)
  val cycle : ('s, 'd) Level.lvl array -> ('s, 'd) t
end

(** [reset_fn t] is the reset function [t] was built with. *)
val reset_fn : ('s, 'd) t -> ('s, 'd) Reset.t
