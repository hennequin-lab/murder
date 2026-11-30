(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** One evaluation, as numbers.

    The reference reports four things about a policy on a suite, and they are
    the four this module keeps:

    - **return** — the undiscounted sum of the rewards of an episode, which on
      a solved episode is one plus the shaping and on a failure is minus one;
    - **length** — the number of environment steps the episode survived, out of
      {!Kinetix.Spec.max_timesteps};
    - **solve rate** — the fraction of attempts that reached the goal, which is
      the headline number of every Kinetix paper;
    - **best of k** — the probability that *some* attempt out of [k] solves it,
      the "with retries" number a deployment cares about.

    An evaluation is a *suite* of levels, each attempted several times, because
    the point of a Kinetix result is generalisation across tasks and a single
    level's episode is dominated by its initial condition. The reduction over
    attempts is the mean for the first three and the plug-in estimate
    [1 - (1 - p)^k] over the per-level rate for the fourth; the reduction over
    levels is the mean, unweighted, so a suite of ten easy and forty hard levels
    reports the mean of forty-four tenths rather than a number dominated by the
    hard half.

    {b What is deliberately absent.} Regret, performance-optimality and
    learnability are curriculum metrics: they compare a *training* run's
    levels against an oracle. They belong to the curriculum code that is out of
    scope ([doc/plan.md] §M6) and would be a lie in a module that only sees
    episodes. *)

type episode =
  { length : float (** environment steps taken; [1] to [max_timesteps]. *)
  ; returns : float (** the undiscounted return. *)
  ; solved : bool
  ; goal_distance : float
    (** the distance the episode ended at; [0] when no goal pair exists. *)
  ; timed_out : bool
    (** whether it ended by the budget rather than by a contact, which is
        the difference between "did not solve it" and "did not solve it
        within the budget". *)
  }

type level =
  { name : string
  ; episodes : episode array
  }

type t =
  { suite : string
  ; attempts : int
  ; levels : level array
  }

val pp_episode : Format.formatter -> episode -> unit

(** [pp_episode] and [pp] format one line and a table. The table is what a
    terminal run prints; a tracked run logs the numbers instead. *)
val pp : Format.formatter -> t -> unit

(** {1:reductions Reductions} *)

val mean_return : t -> float
val mean_length : t -> float

(** [mean_return t], [mean_length t] and [solve_rate t] are the unweighted
    means over the suite's levels of the corresponding per-level means over its
    attempts.

    A suite with no levels gives [nan], not [0]: an empty evaluation has no
    answer and a silent zero would look like a failure. *)
val solve_rate : t -> float

(** [solve_rate_of_level l] is the fraction of [l]'s attempts that solved it,
    in [[0;1]]. An empty attempt list gives [nan]. *)
val solve_rate_of_level : level -> float

(** [solve_rate_best_of_k k t] is the mean over levels of
    [1 - (1 - p)^k] where [p] is the level's solve rate: the plug-in estimate
    of solving the level at least once in [k] attempts. [k = 1] recovers
    {!solve_rate}.

    The reference's [solve_rates_best_of_k] is a maximum over attempts rather
    than this estimator; the two agree in the limit and differ on a suite with
    one attempt per level. This one is stated because it is what a reader
    assumes. *)
val solve_rate_best_of_k : int -> t -> float

(** [per_level_return t] is each level's mean return, in the suite's order. It
    is what a bar chart of a report draws, and what a paired comparison between
    two policies needs. *)
val per_level_return : t -> (string * float) array

(** {1:tracking Tracking} *)

(** [to_assoc t] is every scalar a tracked run logs, with the keys munin and a
    dashboard expect:

    {v   eval/return, eval/length, eval/solve_rate, eval/solve_rate_best_of_k v}

    A library does not log: the executable that owns the loop does, and it logs
    this association. It is here so that two experiments cannot disagree about
    what "eval/return" means. *)
val to_assoc : t -> (string * float) list

(** [of_results ~suite ~attempts results] assembles an evaluation. It exists so
    that a caller that ran its own loop — a batch of environments under one
    {!Rune.vmap}, say — can report through the same numbers rather than a second
    implementation. *)
val of_results : suite:string -> attempts:int -> (string * episode array) list -> t
