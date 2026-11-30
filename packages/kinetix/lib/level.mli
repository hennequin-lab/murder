(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A level: a world, the parameters it was recorded with, and the geometry to
    build another one.

    Kinetix's unit of content is not a scene graph and not an MJCF file: it is
    a serialised world state at a fixed capacity, which is why the 74 shipped
    levels are 74 JSON files that each hold a full tensor dump. That is a good
    format for a fixed-capacity engine and a poor one to author by hand, so
    this module pairs the state with the builders the reference exposes
    ([add_rectangle_to_scene] and friends), and {!Level_io} reads and writes the
    reference's own encoding.

    A level holds its own {!Spec} and {!Params} because both are recorded in
    the file. When an environment runs a level it uses the *environment's*
    parameters — that is how a training run changes the timestep or the dense
    reward scale for every level at once — so the rule is: a level's numbers
    are its defaults, an environment's are its facts.

    {b The fixture.} Every level starts with {!Spec.num_static_fixated}
    fixated polygons in slots 0 to 3: a floor, a left wall, a ceiling and a
    right wall, in that order, sized to the screen's world extent. They are
    collision mode 2 (collide with everything), have infinite mass and never
    collide with each other ({!Pairing}). A level that wants a different arena
    moves them; a level that wants no floor sets the slot inactive, which is
    how the locomotion set is built. *)

type ('s, 'd) t =
  { spec : Spec.t
  ; params : ('s, 'd) Params.p
  ; state : ('s, 'd) State.s
  }

(** The type for a level whose numbers are ['s] on the device ['d]. *)
type ('s, 'd) lvl = ('s, 'd) t

(** The type for a [float32] level, the dtype the shipped files hold. *)
type 'd f32 = (Nx.float32_elt, 'd) lvl

(** {1:creation Creation} *)

(** [create dtype spec] is an empty level at [spec] with {!Params.default}'s
    numbers and the fixture in place: a floor at the bottom of the screen's
    world box and three walls around it, all fixated, all inactive-bodied in
    the sense that they never move. Gravity is [(0, -9.81)].

    It is the empty world ({!State.create}) plus the fixture, which is the
    state a generator starts from and the state a level file's missing slots
    look like. *)
val create : (float, 's) Nx.dtype -> Spec.t -> ('s, Nx.host) lvl

(** [cast dtype l] is [l] at [dtype]: its parameters and its state. *)
val cast : (float, 's2) Nx.dtype -> ('s, 'd) lvl -> ('s2, 'd) lvl

(** [place p l] is [l] on [p]. *)
val place : 'e Nx.Placement.t -> ('s, 'd) lvl -> ('s, 'e) lvl

(** [with_params l p] is [l] with its parameters replaced. A caller that runs a
    batch of levels at one environment's parameters does this once rather than
    per step. *)
val with_params : ('s, 'd) lvl -> ('s, 'd) Params.p -> ('s, 'd) lvl

(** {1:builders Builders}

    The builders are host functions: they take OCaml floats and return a level
    with one more entity. A level is authored once and stepped many times, so
    the convenience of a float is worth the host round trip; the tensors are
    written with a scatter, so a builder is still a pure function.

    Each returns the level and the new entity's two indices: its slot in its
    own array, and its global shape index — polygons first, then circles —
    which is what a joint, a thruster, a role and the collision matrix take. A
    builder raises [Invalid_argument] when its container is full: a level that
    silently drops a body is worse than one that refuses to be built. *)

(** [add_polygon l ~position ~vertices ...] adds a polygon whose local vertices
    are [vertices], clockwise, first vertex top-left, and whose [position] is
    its **centroid**. The vertices are taken relative to the position, i.e. the
    caller passes them as the file stores them.

    The mass and inertia are derived from the geometry and [density] by
    {!Body.recompute_mass}; [fixated] then zeroes them, which is the engine's
    static test. [mode] defaults to 1; the fixture uses 2. *)
val add_polygon
  :  ('s, Nx.host) lvl
  -> position:float * float
  -> vertices:(float * float) array
  -> ?rotation:float
  -> ?velocity:float * float
  -> ?angular_velocity:float
  -> ?density:float
  -> ?friction:float
  -> ?restitution:float
  -> ?mode:int
  -> ?fixated:bool
  -> ?role:int
  -> unit
  -> ('s, Nx.host) lvl * int * int

(** [add_rectangle l ~position ~dimensions ...] is {!add_polygon} with the four
    corners of a [dimensions] rectangle, in the reference's order: top-left,
    top-right, bottom-right, bottom-left. It is the shape every shipped level
    is made of. *)
val add_rectangle
  :  ('s, Nx.host) lvl
  -> position:float * float
  -> dimensions:float * float
  -> ?rotation:float
  -> ?velocity:float * float
  -> ?angular_velocity:float
  -> ?density:float
  -> ?friction:float
  -> ?restitution:float
  -> ?mode:int
  -> ?fixated:bool
  -> ?role:int
  -> unit
  -> ('s, Nx.host) lvl * int * int

(** [add_circle l ~position ~radius ...] adds a circle. Its inertia is
    [π r⁴ ρ / 4] and its mass [π r² ρ], the reference's closed form. *)
val add_circle
  :  ('s, Nx.host) lvl
  -> position:float * float
  -> radius:float
  -> ?rotation:float
  -> ?velocity:float * float
  -> ?angular_velocity:float
  -> ?density:float
  -> ?friction:float
  -> ?restitution:float
  -> ?mode:int
  -> ?fixated:bool
  -> ?role:int
  -> unit
  -> ('s, Nx.host) lvl * int * int

(** [add_joint l ~a ~b ~a_position ~b_position ...] pins global shape [a] to
    global shape [b] at the given local attach points.

    [fixed] holds the relative angle; [limits] is a range in radians that the
    relative angle is kept inside; both may be absent, which is a plain pin.
    [channel] is the motor binding, [automatic] makes the motor ignore the
    action and run at full speed. Adding a joint also updates the level's
    collision matrix: the two shapes it connects can no longer touch, or the
    pin and the contact would fight. *)
val add_joint
  :  ('s, Nx.host) lvl
  -> a:int
  -> b:int
  -> a_position:float * float
  -> b_position:float * float
  -> ?motor_on:bool
  -> ?motor_speed:float
  -> ?motor_power:float
  -> ?fixed:bool
  -> ?limits:float * float
  -> ?channel:int
  -> ?automatic:bool
  -> unit
  -> ('s, Nx.host) lvl * int

(** [add_thruster l ~object_index ~position ~rotation ...] adds a nozzle to a
    shape, at [position] in the shape's frame, pointing along [rotation]. The
    direction is the thrust direction: a thruster at the centre pointing up
    lifts the body. *)
val add_thruster
  :  ('s, Nx.host) lvl
  -> object_index:int
  -> position:float * float
  -> rotation:float
  -> ?power:float
  -> ?channel:int
  -> unit
  -> ('s, Nx.host) lvl * int

(** [set_goal l ~shape ~role] sets one shape's role. The reference's levels
    use role 1 for the agent, 2 for the goal and 3 for a hazard; {!Reward} is
    what gives those meanings. *)
val set_goal : ('s, Nx.host) lvl -> shape:int -> role:int -> ('s, Nx.host) lvl

(** {1:inspection Inspection} *)

(** [global_index spec ~polygon] is the unified shape index of a polygon slot,
    which is the slot itself. *)
val global_index : Spec.t -> polygon:int -> int

(** [global_index_circle spec ~circle] is [num_polygons + circle]. *)
val global_index_circle : Spec.t -> circle:int -> int

(** [num_active l] is [(polygons, circles, joints, thrusters)], counting active
    slots. It reads the flags on the host. *)
val num_active : ('s, Nx.host) lvl -> int * int * int * int

(** [validate l] is [Ok ()] when the level is internally consistent and
    [Error message] otherwise. It checks what a file can get wrong and a step
    would not notice:

    - {!Spec.validate} and {!Params.validate};
    - {!State.validate}, which covers shapes, indices and bindings;
    - the stored inverse masses and inertias, against
      {!State.recompute_mass}'s, to a relative tolerance of [1e-3]. A level
      whose mass field disagrees with its geometry is a level that was edited
      by hand or written by a version of the tool that computed it differently,
      and it steps as whatever the field says, which is not what the author
      meant. This is the one check that reading a file cannot do without the
      geometry, which is why it lives here. *)
val validate : ('s, Nx.host) lvl -> (unit, string) result

(** [pp ppf l] formats a one-line summary: the capacity, the active counts, the
    roles in use and the goal distance at the recorded state. *)
val pp : Format.formatter -> ('s, Nx.host) lvl -> unit
