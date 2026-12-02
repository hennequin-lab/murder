(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** One physics step, and the compiled step.

    The order is Jax2D's and it is the whole of the engine:

    {v
      gravity  ->  motors  ->  thrusters  ->  manifolds  ->  warm start
               ->  sweeps (joints, contacts) × n
               ->  write the accumulators back
               ->  integrate (semi-implicit Euler)  ->  clip  ->  refresh caches
    v}

    Every one of those stages is a pure function of the state, and the state is
    the whole input: there is no hidden mass matrix, no scratch buffer and no
    body tree. That is the property that makes a Kinetix world cheap to batch
    and to differentiate, and it is why a step is one tensor program.

    Two details a caller should not have to discover. Gravity enters the
    *velocity* before the manifolds are built, so a contact's restitution
    target includes one step of it. And a motor's and a thruster's impulse is
    applied once, before the solver, so it is neither warm-started nor
    constrainable — an agent that fires the thrusters into a wall simply loses
    the force to the contact's push-back in the same step. *)

(** {1:config Config} *)

(** The type for the structural decisions a step makes about a world. They are
    host values, read once, because a traced program may not read an iteration
    count or a flag out of a tensor. *)
type config

(** [config spec] is [spec]'s own schedule: {!Spec.solver_iterations} sweeps
    and {!Spec.warm_start}. [iterations] and [warm_start] override it, which is
    a *policy* decision rather than a property of the world — a training run
    may want four sweeps — so they are arguments here and not fields of
    {!Spec}.

    Two configurations with equal fields produce the same program, so a caller
    that compiles many worlds should keep one per shape. *)
val config : ?iterations:int -> ?warm_start:bool -> Spec.t -> config

(** [iterations c] is the sweep budget [c] holds. *)
val iterations : config -> int

(** [warm_start c] is whether [c] applies the previous step's impulses. *)
val warm_start : config -> bool

(** {1:step Step} *)

(** [step config pairing params t control] is one physics step, in the order
    above. [pairing] is the world's candidate pairs and [control] the
    already-mapped per-joint and per-thruster channel values: this function
    never looks at an action space, which is {!Action.process}'s job.

    It reads [t]'s bodies, joints, thrusters, collision matrix, gravity and the
    accumulated contacts, and it writes all of them. The task half of the state
    — roles, densities, bindings, timestep, last distance — is carried through
    untouched, so a step cannot change the task. *)
val step
  :  config
  -> Pairing.t
  -> ('s, 'd) Params.physics
  -> ('s, 'd) State.s
  -> ('s, 'd) Action.c
  -> ('s, 'd) State.s

(** [advance params t] is the integration half of the step alone: positions
    advance by [dt] times the current velocities, then the state is clipped and
    the thruster caches are refreshed. A caller that wants the kinematics of a
    pose without solving anything — a renderer, a replay, a gradient that holds
    the impulses fixed — uses this. *)
val advance : ('s, 'd) Params.physics -> ('s, 'd) State.s -> ('s, 'd) State.s

(** {1:compiled The compiled step} *)

(** The type for a compiled step: the step as one program at one dtype and one
    device — ADR 3's rule that a program is per storage — and the capacity it
    was built for. The pair table and the schedule it closed over are inside the
    program. *)
type ('s, 'd) t

(** [compile config pairing physics] is the step of a world with those
    capacities, at [physics]'s dtype and device, ready to run. [physics] is the
    witness that names them and nothing else is read from it: the program's
    arrays are the state's and the control's, and they must agree.

    The program is traced and compiled **here**, not on the first {!run}: a
    program built inside [run] would be compiled on every call — measured at
    10 s a call against 0.4 ms once — because {!Rune.jit} caches its programs in
    the value it returns. Compiling costs about ten seconds at [m]'s capacity
    and minutes at [l]'s, which is why a caller that steps a thousand times
    compiles once and a test that steps three times calls {!step}. *)
val compile : config -> Pairing.t -> ('s, 'd) Params.physics -> ('s, 'd) t

(** [run t params state control] is [step] through the compiled program. The
    dtype and the device are the program's: a state at another dtype or device
    is a type error, not a silent copy. *)
val run
  :  ('s, 'd) t
  -> ('s, 'd) Params.physics
  -> ('s, 'd) State.s
  -> ('s, 'd) Action.c
  -> ('s, 'd) State.s

(** [spec t] is the capacity [t] was compiled for. *)
val spec : ('s, 'd) t -> Spec.t

(** [shape_key spec] is the string a compiled step is specialised on: every
    capacity that changes an array shape or a loop bound, and nothing that does
    not. It is the key of a compile cache, and it is what {!Spec.equal} has to
    agree on. *)
val shape_key : Spec.t -> string

(** {1:replay Replay} *)

(** [replay config pairing params t controls] is every state the world passes
    through, starting with [t] itself: a rollout of a fixed length, each step
    the *compiled* step, so the trace and the compile are paid once for the
    whole replay.

    It is a host loop over that one program, not a {!Rune.scan}, and the reason
    is the return type: a scan's outputs are stacked along a new leading axis,
    and [Nx.Ptree]'s leaf map is shape-preserving, so a batched state cannot be
    unstacked into an array of states without a hand-written slice of every
    leaf. The array is materialised, so a long rollout is a long array. A
    caller that wants a rollout *inside* a program — a reward, a
    gradient-through-time, or a batched rollout — wants {!Rune.scan} over
    {!run} itself, with the control array stacked into one array with a
    leading step axis; that is one call into the compiled step per step here,
    and one call in total there. *)
val replay
  :  config
  -> Pairing.t
  -> ('s, 'd) Params.physics
  -> ('s, 'd) State.s
  -> ('s, 'd) Action.c array
  -> ('s, 'd) State.s array
