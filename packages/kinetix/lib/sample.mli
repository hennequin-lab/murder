(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Where levels come from.

    Two distributions produce the worlds a Kinetix experiment trains and
    evaluates on, and they are not interchangeable:

    - {!Kinetic} is the paper's random level: a floor with a colour, a green
      shape and a blue shape, at least one way to act on them (a motor or a
      thruster), then the remaining shape budget filled with loose and jointed
      bodies, a few thrusters, and the roles swapped half the time so that no
      side of the arena is privileged. It is the distribution behind "millions
      of procedurally generated tasks".
    - {!Locomotion} is a body with legs: a torso, one or two legs with ankles,
      hinged with motors and limits, standing on a floor, with the goal to the
      right or the left. It is the morphology the locomotion suite is about,
      and it is a distribution over *morphology*, not over props.

    Both are built out of the same two primitives: {!propose}, which draws
    several candidates from a mutator and keeps the one that collides least,
    and {!permute}, which canonicalises the entity order so a model cannot key
    on slot number. The collision filter is what makes a random level playable:
    a body spawned inside another is a body whose first step is an explosion.

    {b Randomness.} Every draw is a {!Nx.Rng} key, threaded explicitly, so a
    sample is a pure function of its key and a batch of samples is
    {!Rune.vmap} over one program. A sampler is therefore reproducible from the
    key alone, which is what a curriculum needs to replay a level it liked.

    {b Scope.} This module produces *levels*. The curriculum machinery that
    scores them (PLR, ACCEL, SFL) is a training-side algorithm and is out of
    scope; see [doc/plan.md] §M6 and its deferred list. What is here is what an
    environment's reset needs. *)

type family =
  [ `Kinetic (** the reference's random level; see {!t} *)
  | `Locomotion (** a legged body on a floor *)
  ]

(** [pp_family ppf f] formats the family as [kinetic] or [locomotion]. *)
val pp_family : Format.formatter -> family -> unit

type t

(** The type for a sampler. It holds the capacity it draws at, the parameters
    it stamps on a level, and the distribution's own knobs; it holds no state. *)

(** [create ?params ?proposals ?floor_role_distribution ?add_thruster_chance spec family]
    is the sampler of [family] at [spec].

    [proposals] is how many candidates {!propose} draws — 8 by the reference,
    and 1 when the world has at most seven shape slots, because a small level
    has no room to be lucky. [floor_role_distribution] is the probability of
    each floor role, [[|0.75; 0.; 0.25; 0.]|] by default: a normal floor
    three times in four, a blue one otherwise, never green or red. And
    [add_thruster_chance] is the probability that each spare thruster slot is
    filled, [0.75] by default.

    A sampler whose capacity is below what the family needs — fewer than four
    fixture polygons, no room for an agent, a goal and a motor — raises
    [Invalid_argument] naming the field. A distribution that silently produced
    a level with no task would make an experiment's numbers meaningless. *)
val create
  :  ?proposals:int
  -> ?floor_role_distribution:float array
  -> ?add_thruster_chance:float
  -> Spec.t
  -> family
  -> t

val spec : t -> Spec.t
val family : t -> family
val proposals : t -> int
val floor_role_distribution : t -> float array

(** Accessors. The three knobs are exposed because a run logs the sampler it
    drew its levels with, and a report that cannot say what distribution it
    used is not reproducible. *)
val add_thruster_chance : t -> float

(** [sample t key] is one world drawn from [t]. It is host code: a sample runs
    once per episode reset, and drawing it with the builders keeps the
    distribution readable. {!permute} is the tensor program; a batched sampler
    would draw each level's arrays with gathers and scatters, which is
    [doc/plan.md] §M6's deferred half.

    The result is a state at [t]'s capacity with the fixture in place, the
    active slots contiguous and every mass consistent with its geometry. It is
    a *state*, not a {!Level.lvl}: the level's parameters are the sampler's and
    the environment's, so carrying them per sample would only give a caller two
    places to disagree.

    It is a [float32] world at the key's device — a level file is [float32] and
    a sampled world is a level without parameters, so the sampler carries no
    dtype — and [State.cast] is how a caller asks for another one. *)
val sample : t -> 'd Nx.Rng.key -> 'd State.f32

(** {1:primitives Primitives} *)

(** [propose ~count state f key] draws [count] proposers from [f], one per key
    derived from [key], and keeps the one that collides least. [f] returns a
    candidate and a penalty — zero for a candidate that is valid, a large
    number for one that is degenerate, which is how the reference prefers a
    visible joint over an invisible one.

    The collision score is the number of active manifolds the candidate would
    have, so the filter is a cheap proxy for "spawn it somewhere it fits". The
    first minimum wins, so the result is a function of the keys and the order.

    It is exposed because a *mutator* — a curriculum that edits a level rather
    than drawing one — needs exactly this and would otherwise reimplement it;
    see [doc/plan.md] §M6 for why mutators are deferred. *)
val propose
  :  count:int
  -> ('s, 'd) State.s
  -> ('d Nx.Rng.key -> ('s, 'd) State.s -> ('s, 'd) State.s * (float, 's, 'd) Nx.t)
  -> 'd Nx.Rng.key
  -> ('s, 'd) State.s

(** [permute spec key state] is {!State.permute}. It is here as well because it
    is the last step of every draw and the first thing a distribution does when
    it makes a level from a template. *)
val permute : Spec.t -> 'd Nx.Rng.key -> ('s, 'd) State.s -> ('s, 'd) State.s

(** [floor_extent spec] is the [(left, right, bottom, top)] of the world box in
    world units — [[0, 5] × [0, 5]] at the defaults — derived from
    {!Spec.screen} and {!Spec.pixels_per_unit}.

    A distribution places everything inside it, and the pixel renderer draws
    exactly it, so the two must come from one function. It is what {!Level.create}
    uses to size the fixture. *)
val floor_extent : Spec.t -> float * float * float * float
