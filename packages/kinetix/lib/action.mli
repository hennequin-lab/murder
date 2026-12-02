(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Actions: the three spaces Kinetix offers and how one reaches the physics.

    An action has [num_motor_bindings + num_thruster_bindings] components —
    four motor channels and two thruster channels at every preset. A component
    is not a joint: the level's {!State.Binding} says which joints and
    thrusters listen to which channel, so one component can drive several
    parts, and a level that leaves a channel unused simply wastes it.

    Three encodings address the same channels:

    - {!Continuous} — a box [[-1;1]], with a thruster's component read as its
      magnitude so that the box's negative half means "off";
    - {!Discrete} — one of [2 × num_motor_bindings + 1 + num_thruster_bindings]
      categories: motor [i] forward, motor [i] backward, no-op, then one
      category per thruster channel;
    - {!Multi_discrete} — one categorical per component, three values per
      motor (forward, backward, off) and two per thruster (on, off), which is
      the space a discrete-action model over a variable number of parts wants.

    {!process} turns any of the three into a {!control}: a per-joint angular
    velocity target and a per-thruster throttle, which is the only action
    representation the physics sees. A joint whose motor is automatic
    ({!State.Binding.motor_auto}) ignores the channel and runs at full speed in
    the direction the level chose, which is how a level keeps a part out of the
    agent's hands. *)

(** {1:spaces Spaces} *)

type kind =
  [ `Continuous (** see {!Continuous} *)
  | `Discrete (** see {!Discrete} *)
  | `Multi_discrete (** see {!Multi_discrete} *)
  ]

(** [pp_kind ppf k] formats the kind as [continuous], [discrete] or
    [multi_discrete], which is what a config file and a log line say. *)
val pp_kind : Format.formatter -> kind -> unit

(** [kind_of_string s] is the kind a config file's name denotes, or
    [Error message] naming the accepted spellings. *)
val kind_of_string : string -> (kind, string) result

(** The type for an action space, described rather than sampled from. *)
type space =
  { shape : int array (** the shape of one action. *)
  ; lo : float array
  ; hi : float array
    (** the inclusive bounds of each component. For a categorical space
        [hi] is the number of values, not the largest value. *)
  ; integer : bool
    (** whether the components are integers. A caller that samples needs
        to know, and a model needs it for its head. *)
  }

(** [space kind spec] is the space [kind] offers at that capacity:

    {v
      Continuous:     shape [|MB+TB|], lo [-1 … -1 0 … 0], hi [|1 … 1|]
      Discrete:       shape [||],         lo [|0|],          hi [|2 MB + 1 + TB|]
      Multi_discrete: shape [|MB+TB|], lo [0 … 0],           hi [|3 … 3 2 … 2|]
    v}

    The bounds are floats even for a categorical space, so that one record
    describes all three and a caller does not branch to find the width. *)
val space : kind -> Spec.t -> space

(** {1:control Control} *)

type ('a, 'd) t =
  { motor : 'a
    (** [[J]], the angular velocity target of each joint's motor, in units
        of {!Params.Physics.base_motor_speed}. Zero is "no drive"; a joint
        whose motor is off ignores it. *)
  ; thruster : 'a
    (** [[T]], the throttle of each thruster in [[0;1]], multiplied by its
        own [power] and by {!Params.Physics.base_thruster_power}. *)
  }
[@@deriving ptree]

type ('s, 'd) c = ((float, 's, 'd) Nx.t, 'd) t

(** [ptree ()] describes a control to the transformations. *)
val ptree : unit -> (((float, 's, 'd) Nx.t, 'd) t, 'd) Nx.Ptree.t

(** [create dtype spec] is the null control: every motor at zero, every
    thruster off. *)
val create : (float, 's) Nx.dtype -> Spec.t -> ('s, Nx.host) c

val cast : (float, 's2) Nx.dtype -> ('s, 'd) c -> ('s2, 'd) c
val place : 'e Nx.Placement.t -> ('s, 'd) c -> ('s, 'e) c

(** {1:mapping Mapping} *)

(** [channels kind spec action] decodes [action] into its clamped
    [[num_motor_bindings + num_thruster_bindings]] channel vector: motor
    channels in [[-1; 1]] followed by thruster channels in [[0; 1]], before any
    world binding is read.

    For [`Continuous] it is linear inside those bounds, so passing it (or raw
    [action]) to a squared regulariser gives isotropic curvature across all
    policy channels, including channels a particular level leaves unbound. *)
val channels : kind -> Spec.t -> (float, 's, 'd) Nx.t -> (float, 's, 'd) Nx.t

(** [process kind spec state action] maps one action of [kind] — a tensor of
    the shape {!space} gives — onto the state's bindings. It is a pure tensor
    function of the action and the binding arrays, so it batches and
    differentiates with everything else.

    The mapping, for each kind:

    - {!Continuous}: component [k] of a motor channel is clamped to [[-1;1]];
      a thruster channel to [[0;1]], because the encoder reads the magnitude.
      A joint whose binding is automatic gets [1].
    - {!Discrete}: the single integer is decoded into a one-hot channel
      vector, then processed as the continuous case; the last motor category
      is the no-op.
    - {!Multi_discrete}: each component is a category — motor [0] is off, [1]
      is forward, [2] is backward; thruster [0] is off, [1] is on — then
      processed as the continuous case.

    The joint and thruster arrays are gathered through {!State.Binding}, so
    {!control.motor} already has one entry per joint. *)
val process : kind -> Spec.t -> ('s, 'd) State.s -> (float, 's, 'd) Nx.t -> ('s, 'd) c

(** [effort state control] is [[J + T]], the drives in [control] masked to the
    joints and thrusters of [state] that are active, attached to mobile active
    bodies, and under agent control (excluding fixed joints, unmotored joints
    and {!State.Binding.motor_auto} slots). *)
val effort : ('s, 'd) State.s -> ('s, 'd) c -> (float, 's, 'd) Nx.t

(** [noop kind spec dt] is the action that does nothing, in [kind]'s encoding
    and at dtype [dt]: an all-zero box for {!Continuous}, the no-op category
    for {!Discrete}, all zeros for {!Multi_discrete}. [dt] is explicit because
    a no-op carries no world to take a dtype from, and a host array would pin
    a traced program to the host.

    It is what an evaluation loop sends on a padded step, and what a replay
    that holds a level still starts from. *)
val noop : kind -> Spec.t -> (float, 's) Nx.dtype -> (float, 's, Nx.host) Nx.t

(** [sample kind spec dt key] is a uniformly drawn action of [kind] at dtype
    [dt]. {!Continuous}
    draws the motor channels in [[-1;1]] and the thruster channels in [[0;1]],
    which is not the box it advertises but is the distribution a random policy
    wants: a negative throttle is off. {!Multi_discrete} draws each component
    uniformly over its categories, and {!Discrete} over its categories. *)
val sample
  :  kind
  -> Spec.t
  -> (float, 's) Nx.dtype
  -> 'd Nx.Rng.key
  -> (float, 's, 'd) Nx.t

(** [valid_mask spec state] is a [[num_actions]] bool mask: channel [k] is
    valid when some active, non-fixed joint or some active thruster is bound to
    it. Kinetix computes it for behaviour-cloning data, where an action on a
    channel no part listens to is not an action; it is here because a random
    policy and a data loader both want it, and because it is the only place the
    binding's validity rule is written.

    It reads the bindings on the host, so it is not part of a step. *)
val valid_mask : Spec.t -> ('s, Nx.host) State.s -> (float, 's, Nx.host) Nx.t
