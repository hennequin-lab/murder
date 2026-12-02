(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What an agent sees.

    Five encodings of the same world, three of which are a single vector and
    two of which are a tree:

    - {!Pixels} — the rasteriser's image, [125 × 125 × 3] at the defaults, plus
      the gravity scalar. It is a tree, [image] and [global_info], because that
      is what the reference returns and what a vision model takes;
    - {!Symbolic_flat} — one vector of every entity's features, concatenated in
      entity order. The fixture's walls and ceiling are dropped, because they
      never move and their features are four constants; the floor is kept, so a
      model can see the ground;
    - {!Symbolic_flat_padded} — the same features as a matrix, one row per
      entity, right-padded so every row is the same width, with the entity's
      type and the gravity appended. This is the encoding a transformer over a
      variable number of parts wants;
    - {!Symbolic_entity} — the features kept apart by type, with the masks and
      the two index arrays a relational model needs, plus the four attention
      masks the reference derives (all pairs, pairs that may collide, pairs
      joined, pairs touching);
    - {!Blind} — a one-hot of the timestep. It exists so that a control
      experiment can be run against the same interface, and it is the reason
      {!Spec.max_timesteps} is in the capacity rather than in a parameter.

    {b The feature vector.} Every shape, joint and thruster is encoded from the
    same base of twelve numbers — position, velocity, inverse mass, inverse
    inertia, density, a squashed angular velocity, a one-hot role,
    [sin(rotation)], [cos(rotation)], friction, restitution — so a shift of a
    body changes one row and nothing else. A polygon appends its half-width
    flag, its vertices in order (padded with [-1], which no real vertex is) and
    whether it has three vertices; a circle appends its radius. A joint appends
    its two attach points, its motor state and an index into the shape array; a
    thruster appends its direction, its power and its parent's index.

    Features are clipped to [±10] and NaN is replaced by zero at the end, in
    every encoding, because a diverged world must not hand a model a NaN. The
    consequence is that a clip is lossy: an observation is a *view* of a world,
    not a serialisation of it, and {!Level_io} is what round-trips a world. *)

type kind =
  [ `Pixels
  | `Symbolic_flat
  | `Symbolic_flat_padded
  | `Symbolic_entity
  | `Blind
  ]

(** [pp_kind ppf k] formats the kind with the spelling a config file uses:
    [pixels], [symbolic_flat], [symbolic_flat_padded], [symbolic_entity],
    [blind]. *)
val pp_kind : Format.formatter -> kind -> unit

(** [kind_of_string s] is the kind a config file names, or [Error message] with
    the accepted spellings. *)
val kind_of_string : string -> (kind, string) result

(** {1:value Values} *)

module Entity : sig
  (** The per-entity encoding. Every field has an entity axis first and a batch
      axis in front of it, as everywhere else.

      The reference appends a gravity column to each polygon and circle row;
      this encoding does not, because gravity is one global number that
      {!Symbolic_flat} and {!Symbolic_flat_padded} carry once, so a row's width
      is the same here as in the flat vector's blocks. *)

  type ('a, 'd) t =
    { polygons : 'a (** [[P;26]], a row per polygon, the fixture's included. *)
    ; circles : 'a (** [[C;18]] *)
    ; joints : 'a
      (** [[2J;22]], two rows per joint: one from each side, so a model
          reads the joint from either body's point of view. *)
    ; thrusters : 'a (** [[T;8]] *)
    ; polygon_mask : 'a (** [[P]], bool: the body is active. *)
    ; circle_mask : 'a (** [[C]], bool. *)
    ; joint_mask : 'a (** [[2J]], bool. *)
    ; thruster_mask : 'a (** [[T]], bool. *)
    ; joint_indices : 'd Nx.int32_t
      (** [[2J;2]]: the global shape index of each joint's two
          bodies, [(0, 0)] on an inactive joint. *)
    ; thruster_indices : 'd Nx.int32_t
      (** [[T]]: the global shape index of each thruster's body. *)
    ; attention : 'a
      (** [[4;N;N]], bool: the four relational masks, on an axis before the
          pair. Channel 0 is every active pair, 1 is the pairs allowed to
          collide, 2 is the pairs joined by a joint, 3 is the pairs
          touching now. Masks are only ever on active shapes. *)
    }
  [@@deriving ptree]

  type ('s, 'd) e = ((float, 's, 'd) Nx.t, 'd) t

  (** [ptree ()] describes a {!t} to the transformations. *)
  val ptree : unit -> (((float, 's, 'd) Nx.t, 'd) t, 'd) Nx.Ptree.t
end

type ('s, 'd) value =
  | Tensor of (float, 's, 'd) Nx.t
  (** One array: {!Symbolic_flat}, {!Symbolic_flat_padded} and {!Blind}. *)
  | Pixels of
      { image : (float, 's, 'd) Nx.t
      ; global_info : (float, 's, 'd) Nx.t
        (** [[1]]: the vertical gravity over ten, so a model can tell which
            way is down when a level flips it. *)
      }
  | Entity of ('s, 'd) Entity.e

(** The type for an observation whose numbers are ['s] on the device ['d]. *)
type ('s, 'd) v = ('s, 'd) value

(** [ptree ()] describes any {!v} to [Rune.scan], [Rune.vmap] and [Rune.jit],
    tagging the variant case before walking its arrays. *)
val ptree : unit -> (('s, 'd) v, 'd) Nx.Ptree.t

(** The shape of an observation, described rather than sampled from. A tree's
    shape is a list of [(name, shape)] because a backend that has to allocate
    output wants to know the layout, not the values. *)
type shape =
  | Tensor of int array
  | Pixels of int array * int array
  | Entity of (string * int array) list

(** [shape kind spec] is the shape [kind] produces at [spec]:

    {v
      Pixels:              ([W/ds; H/ds; 3], [|1|])
      Symbolic_flat:       [| (P - (SF-1)) × 26 + C × 18
                              + J × (22 + 2N) + T × (8 + N) + 1 |]
      Symbolic_flat_padded:[| (P - (SF-1)) + C + J + T ; widest + 5 |]
      Symbolic_entity:     the eleven fields of {!Entity}
      Blind:               [| max_timesteps + 1 |]
    v}

    with [N = P + C], [SF] the fixated count and 26/18/22/8 the feature widths
    {!get} documents. A padded matrix's row width is
    [max (26, 18, 22 + 2N, 8 + N)] — the widest entity, which for the shipped
    presets is a polygon's 26 while a joint's [22 + 2N] overtakes it from
    [N = 3] on — plus the four type bits and the gravity, so {!shape} computes
    it rather than quoting a number. *)
val shape : kind -> Spec.t -> shape

(** [get kind spec t] is the observation of [t] in [kind]'s encoding. It is a
    pure function of the state, so it batches and differentiates with the
    step — a gradient can reach a world's parameters through its observation,
    which is what a reparameterised level generator needs.

    A pixel observation costs one rasterisation ({!Pixel.render}); a symbolic
    one costs a handful of gathers. Neither reads the host. *)
val get : kind -> Spec.t -> ('s, 'd) State.s -> ('s, 'd) v

(** [flat spec t] is the [`Symbolic_flat] vector directly, without the
    {!constructor-Tensor} wrapper, for policies inside a traced scan whose
    encoding is fixed. *)
val flat : Spec.t -> ('s, 'd) State.s -> (float, 's, 'd) Nx.t

(** [padded spec t] is the [`Symbolic_flat_padded] matrix directly. *)
val padded : Spec.t -> ('s, 'd) State.s -> (float, 's, 'd) Nx.t

(** [entity spec t] is the [`Symbolic_entity] record directly. *)
val entity : Spec.t -> ('s, 'd) State.s -> ('s, 'd) Entity.e

(** [blind spec t] is the [`Blind] one-hot timestep vector directly. *)
val blind : Spec.t -> ('s, 'd) State.s -> (float, 's, 'd) Nx.t

(** [clip] is 10., the bound every symbolic feature is clipped to. It is
    exposed because a test that reproduces a feature wants to apply the same
    bound, and because a model's input normalisation is often stated relative
    to it. *)
val clip : float

(** [num_base_features spec] is [12 + num_shape_roles] = 16 by default: the
    twelve numbers every entity shares plus the role one-hot. It is the first
    column of every row of {!Entity} and the first block of a flat vector. *)
val num_base_features : Spec.t -> int
