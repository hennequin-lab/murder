(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The task's reward.

    Every Kinetix task is the same sentence: bring the green shape together
    with the blue one without touching the red one. A level says it by giving
    each shape a role, and the reward is a function of which role pairs are in
    contact — not of coordinates, not of a goal region. The mechanism is a
    product of the two roles of each candidate pair:

    {v
      role_a × role_b = 2   →  the agent and the goal touch     +1
      role_a × role_b = 3   →  the agent and a hazard touch     −1
      anything else         →  no reward
    v}

    Roles are therefore [1] for the agent, [2] for the goal and [3] for a
    hazard; [0] is decoration. A pair of two goals ([4]) or two hazards ([9])
    is ignored, and a shape with no role never scores. A step in which both
    happen is [−1]: the hazard wins, because the task is to reach the goal
    *without* touching it.

    {b Shaping.} The reward also carries a term that rewards closing the
    distance between the agent and the goal, scaled by
    {!Params.Task.dense_reward_scale}, with [0] turning it off. The distance is
    a sum of **centroid** distances over the same role-product-2 pairs — not a
    surface distance, so a large goal scores like a small one — and the term is
    the *change* in it since the previous step, so it integrates to the total
    distance closed and cannot be farmed by standing still.

    {b Why it is a separate module.} A reward is where a task is specified, and
    a test wants to state it on a hand-built contact rather than infer it from
    a trajectory. {!sparse} and {!distance} read the manifolds, {!dense} reads
    the distance and the previous one, and an environment composes them
    ({!Env}). *)

type ('a, 'd) t =
  { solved : 'a (** 0-d, bool: a role-product-2 pair is in contact this step. *)
  ; distance : 'a
    (** 0-d: the summed centroid distance of the role-product-2 pairs, or
        [0] when the level has no such pair. *)
  }
[@@deriving ptree]

(** The type for the quantities a reward reads, as tensors. *)
type ('s, 'd) i = ((float, 's, 'd) Nx.t, 'd) t

(** [ptree ()] describes a {!t} to the transformations. *)
val ptree : unit -> (((float, 's, 'd) Nx.t, 'd) t, 'd) Nx.Ptree.t

(** [info ?pairing spec t] is [(solved, distance)] of the contacts [t] records.
    It reads {!State.contact}, so it is the manifolds of the last step; a caller
    that wants the reward of a step calls it on the state the step returned.

    The role masks are the state's: an inactive shape contributes nothing, and
    a contact whose two shapes are inactive cannot fire. A pair that is not a
    candidate — welded by a joint, or excluded by the collision matrix — has no
    manifold, so it cannot fire either, which is why a level can pin a hazard
    to the agent without making the task impossible. *)
val info : ?pairing:Pairing.t -> Spec.t -> ('s, 'd) State.s -> ('s, 'd) i

(** [sparse ?pairing spec t] is the step's reward before shaping: [1] if a
    role-product-2 contact is active, [−1] if a role-product-3 contact is,
    [0] otherwise. The hazard wins when both are true.

    It is the returned reward when {!Params.Task.dense_reward_scale} is zero,
    which is the sparse task the paper's general agent was also run on. *)
val sparse : ?pairing:Pairing.t -> Spec.t -> ('s, 'd) State.s -> (float, 's, 'd) Nx.t

(** [sparse_and_info ?pairing spec t] is [(sparse spec t, info spec t)] computed
    in one pass over the candidate pairs. *)
val sparse_and_info
  :  ?pairing:Pairing.t
  -> Spec.t
  -> ('s, 'd) State.s
  -> (float, 's, 'd) Nx.t * ('s, 'd) i

(** [distance ?pairing spec t] is the summed centroid distance over the
    role-product-2 pairs. With no such pair it is [0], and the environment's
    dense term is then identically zero — a level without an agent-goal pair is
    a level with no shaping, not a level with a bonus. *)
val distance : ?pairing:Pairing.t -> Spec.t -> ('s, 'd) State.s -> (float, 's, 'd) Nx.t

(** [goal_offset ?pairing spec t] is [[2]], the mean displacement
    [pos_agent - pos_goal] over active role-product-2 candidate pairs, or
    [(0, 0)] when the level has none.

    On a level with one agent and one goal its squared norm is
    [distance spec t]², while as a 2-vector it is linear in the shape
    positions: passing it to a squared loss gives a full-rank 2×2 Gauss-Newton
    block in [(x, y)] rather than the rank-1 projection along the line of sight
    that differentiating the scalar {!val-distance} gives. *)
val goal_offset : ?pairing:Pairing.t -> Spec.t -> ('s, 'd) State.s -> (float, 's, 'd) Nx.t

(** [dense params ~last info] is the shaping term:
    [-(info.distance - last) × dense_reward_scale], or [0] when [last] is the
    sentinel [−1] — the first step of an episode — or when the scale is [0].

    A NaN in the difference is replaced by zero before the select, which is
    what stops a diverged world from handing the learner a NaN reward when the
    episode is about to end anyway. *)
val dense
  :  ('s, 'd) Params.p
  -> last:(float, 's, 'd) Nx.t
  -> ('s, 'd) i
  -> (float, 's, 'd) Nx.t

(** [shaped spec params ~last t info] is {!sparse} plus {!dense}: the reward of
    one environment step. The environment calls it; a test that wants a single
    step's reward calls it on a hand-built state. *)
val shaped
  :  Spec.t
  -> ('s, 'd) Params.p
  -> last:(float, 's, 'd) Nx.t
  -> ('s, 'd) State.s
  -> ('s, 'd) i
  -> (float, 's, 'd) Nx.t

(** [pp ppf info] formats the two numbers. *)
val pp : Format.formatter -> ('s, Nx.host) i -> unit
