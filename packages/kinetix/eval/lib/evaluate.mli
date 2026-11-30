(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Running an evaluation.

    This module owns the loop and nothing else: given an environment and
    something that maps an observation to an action, it runs every level of a
    suite a number of times and returns the numbers {!Metrics} reports. It has
    no model, no optimiser and no notion of training, which is what makes it
    usable from a test, from a notebook and from the command line.

    {b The policy is a function.} A policy takes an observation and a key and
    returns an action — the same shape whether the caller's model is a
    transformer, an MLP, a scripted controller or a uniform random draw. That
    is deliberate: an evaluation is a property of a behavioural policy, and the
    moment this module knows about logits it starts to be a training algorithm.

    {b Attempts.} Each level is attempted [attempts] times — twenty in the
    reference's configs — with the same initial state and a different key, so
    the attempts differ only where the level or the policy is stochastic. A
    stochastic level (a sampled one) draws a fresh world per attempt, which is
    what "evaluating on sampled levels" means. *)

(** [run ?attempts ?on_level env ~policy ~suite levels key] is the evaluation of
    [policy] on [levels] with [env]. [policy] maps an observation and a key to
    an action — the one shape a scripted controller, a uniform draw and a
    model's argmax all have.

    [levels] must all be at [env]'s capacity; {!Kinetix.Suite.load} arranges
    that. The environment's parameters are used, not each level's, so a report
    states one timestep for the whole suite.

    [attempts] defaults to 20. [on_level] is called as each level finishes,
    with its index, its name and its result, so a command-line run can print
    progress without this module owning an output channel.

    {b It is eager.} The loop steps one world at a time on the host, which is
    what a twenty-attempt suite of forty levels can afford; a caller that wants
    a batch vmaps {!Kinetix.Env.step} over the attempts itself and reports
    through {!Metrics.of_results}. The two agree by construction, and
    [doc/plan.md] §M7 is where the batched path lands. *)
val run
  :  ?attempts:int
  -> ?on_level:(int -> string -> Metrics.level -> unit)
  -> ('s, 'd) Kinetix.Env.t
  -> policy:(('s, 'd) Kinetix.Observation.v -> 'd Nx.Rng.key -> (float, 's, 'd) Nx.t)
  -> suite:string
  -> ('s, 'd) Kinetix.Level.lvl array
  -> 'd Nx.Rng.key
  -> Metrics.t

(** [episode env ~policy key state] is one episode from [state] under [policy],
    as the numbers {!Metrics.episode} holds.

    It is exposed because a caller that wants *one* level's episode — a figure,
    a debugging session, a regression test — should not have to assemble a
    suite to get it. The loop is the same: reset is not called, so [state]'s
    timestep must be the episode's first, which is what {!Kinetix.Env.reset}
    returns.

    The episode ends on the environment's own [done_], which already covers the
    goal, a hazard, a non-finite state and the timestep budget; the budget case
    is recorded as [timed_out] rather than being inferred from the length,
    because a level can be shorter than {!Kinetix.Spec.max_timesteps} for other
    reasons. *)
val episode
  :  ('s, 'd) Kinetix.Env.t
  -> policy:(('s, 'd) Kinetix.Observation.v -> 'd Nx.Rng.key -> (float, 's, 'd) Nx.t)
  -> 'd Nx.Rng.key
  -> ('s, 'd) Kinetix.State.s
  -> Metrics.episode
