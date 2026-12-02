(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type kind =
  [ `Pixels
  | `Symbolic_flat
  | `Symbolic_flat_padded
  | `Symbolic_entity
  | `Blind
  ]

let pp_kind ppf = function
  | `Pixels -> Format.pp_print_string ppf "pixels"
  | `Symbolic_flat -> Format.pp_print_string ppf "symbolic_flat"
  | `Symbolic_flat_padded -> Format.pp_print_string ppf "symbolic_flat_padded"
  | `Symbolic_entity -> Format.pp_print_string ppf "symbolic_entity"
  | `Blind -> Format.pp_print_string ppf "blind"

let kind_of_string = function
  | "pixels" -> Ok `Pixels
  | "symbolic_flat" -> Ok `Symbolic_flat
  | "symbolic_flat_padded" -> Ok `Symbolic_flat_padded
  | "symbolic_entity" -> Ok `Symbolic_entity
  | "blind" -> Ok `Blind
  | s ->
    Format.kasprintf
      (fun m -> Error m)
      "%s is not an observation kind: expected pixels, symbolic_flat, \
       symbolic_flat_padded, symbolic_entity or blind"
      s

module Entity = struct
  type ('a, 'd) t =
    { polygons : 'a
    ; circles : 'a
    ; joints : 'a
    ; thrusters : 'a
    ; polygon_mask : 'a
    ; circle_mask : 'a
    ; joint_mask : 'a
    ; thruster_mask : 'a
    ; joint_indices : 'd Nx.int32_t
    ; thruster_indices : 'd Nx.int32_t
    ; attention : 'a
    }
  [@@deriving ptree]

  type ('s, 'd) e = ((float, 's, 'd) Nx.t, 'd) t
  type ('a, 'd) desc = ('a, 'd) t

  module Desc = struct
    type ('a, 'd) t = ('a, 'd) desc

    let walk = walk
  end

  let ptree () = Nx.Ptree.instantiate (module Desc)
end

type ('s, 'd) value =
  | Tensor of (float, 's, 'd) Nx.t
  | Pixels of
      { image : (float, 's, 'd) Nx.t
      ; global_info : (float, 's, 'd) Nx.t
      }
  | Entity of ('s, 'd) Entity.e

type ('s, 'd) v = ('s, 'd) value

let ptree () =
  let entity_ptree = Entity.ptree () in
  Nx.Ptree.v (fun c v ->
    let open Nx.Ptree.Walk in
    match v with
    | Tensor x ->
      case c "Tensor";
      Tensor (tensor c x)
    | Pixels { image; global_info } ->
      case c "Pixels";
      let image = field c "image" tensor image in
      let global_info = field c "global_info" tensor global_info in
      Pixels { image; global_info }
    | Entity e ->
      case c "Entity";
      Entity (structure entity_ptree c e))

type shape =
  | Tensor of int array
  | Pixels of int array * int array
  | Entity of (string * int array) list

let clip = 10.
let num_base_features spec = 12 + spec.Spec.num_shape_roles

(* {2:widths Widths}

   The four per-entity widths of the reference's symbolic renderers. A polygon
   is the base row, a zero is-circle flag, its [max_vertices] vertices as two
   numbers each and its triangle flag; a circle is the base row, its radius and
   a one is-circle flag; a joint is [18] pin, motor and limit columns plus the
   one-hot of its action channel; a thruster is [6] columns plus the one-hot of
   its channel. *)

let polygon_width spec = num_base_features spec + 2 + (2 * spec.Spec.max_vertices)
let circle_width spec = num_base_features spec + 2
let joint_width spec = 18 + spec.Spec.num_motor_bindings
let thruster_width spec = 6 + spec.Spec.num_thruster_bindings

(* The flat and padded encodings rename a joint's and a thruster's indices into
   one-hot columns, which widens those rows by [2N] and [N]. *)
let joint_block_width spec = joint_width spec + (2 * Spec.num_shapes spec)
let thruster_block_width spec = thruster_width spec + Spec.num_shapes spec

let widest_width spec =
  List.fold_left
    max
    0
    [ polygon_width spec
    ; circle_width spec
    ; joint_block_width spec
    ; thruster_block_width spec
    ]

(* The flat and padded encodings keep the floor, slot [0], and drop the walls
   and the ceiling, which never move: a model loses nothing that varies. That
   leaves [P - (SF - 1)] rows. *)
let num_kept_polygons spec = spec.Spec.num_polygons - (spec.Spec.num_static_fixated - 1)

(* {2:helpers Tensor helpers}

   Nothing below reads the host: a capacity's extents size a program and every
   index table is placed beside the state, so the encodings compose with
   [Rune.jit] and [Rune.vmap]. *)

(* The reference clips to [±10] and then replaces NaN by zero, in every
   encoding: a diverged world must not hand a model a NaN. Clamping removes the
   infinities, so only NaN is left to replace. *)
let sanitise x = Nx.nan_to_num ~nan:0. (Nx.clamp ~min:(-.clip) ~max:clip x)

(* [stack_columns cs] is the [n;k] matrix whose row [i] holds [cs]'s [i]th
   element of each column. *)
let stack_columns cs = Nx.stack ~axis:(-1) cs
let num_rows x = (Nx.shape x).(0)
let column_index k x = Nx.slice [ Nx.A; Nx.I k ] x
let row_block low high x = Nx.slice [ Nx.R (low, high) ] x

(* [drop_walls spec x] is [x] without the fixture's walls and ceiling, indices
   [1, num_static_fixated); the floor, slot [0], stays. The axes after the first
   are untouched. *)
let drop_walls spec x =
  Nx.concatenate
    ~axis:0
    [ Nx.slice [ Nx.R (0, 1) ] x
    ; Nx.slice [ Nx.R (spec.Spec.num_static_fixated, spec.Spec.num_polygons) ] x
    ]

(* The reference multiplies every feature row by its entity's mask, so an
   inactive slot contributes zeros rather than its stale geometry. *)
let zero_inactive block mask = Nx.mul block (Nx.unsqueeze ~axes:[ -1 ] mask)

(* [pair_matrix ~like ~n ~rows ~ia ~ib ~flag] is the [n;n] matrix that sums
   [flag] over the pairs [(ia[k], ib[k])]. A pair two manifolds report, or a
   joint seen from both sides, lands twice, so the entries are counts and a
   reader tests them against [0.5]. *)
let pair_matrix ~like ~n ~rows ~ia ~ib ~flag =
  let values =
    Nx.mul
      (Nx.cast (Nx.dtype like) (Nx.one_hot ~num_classes:n ib))
      (Nx.unsqueeze ~axes:[ -1 ] flag)
  in
  let index =
    Nx.broadcast_to [| rows; n |] (Nx.reshape [| rows; 1 |] (Nx.cast Nx.int64 ia))
  in
  Nx.scatter ~combine:Nx.Add ~axis:0 index values (Vec2.zeros ~like [| n; n |])

let index_column ~like pairs column = Vec2.int32_const ~like (Array.map column pairs)

(* The two global shape indices of a joint's bodies as pairs, the form both the
   flat encoding's one-hots and the attention mask read. Rows [0, J) describe
   the joint from [b]'s side, rows [J, 2J) from [a]'s, and an inactive joint
   reports [(0, 0)]. *)
let joint_indices : type s d. (s, d) State.s -> d Nx.int32_t =
  fun t ->
  let joint = t.State.joint in
  let zero = Nx.zeros_like joint.a_index in
  let a = Nx.where (Nx.less_s joint.active 0.5) zero joint.a_index in
  let b = Nx.where (Nx.less_s joint.active 0.5) zero joint.b_index in
  Nx.concatenate ~axis:0 [ Nx.stack ~axis:(-1) [ b; a ]; Nx.stack ~axis:(-1) [ a; b ] ]

(* [gravity_y t] is the vertical gravity over ten: the one number that tells a
   model which way is down when a level flips it. *)
let gravity_y : type s d. (s, d) State.s -> (float, s, d) Nx.t =
  fun t -> Nx.div_s (Vec2.y t.State.gravity) 10.

(* {2:features Per-entity features} *)

(* The twelve numbers every entity shares plus its role one-hot, in the
   reference's order: position, velocity, the inverse mass and inertia, the
   density the mass was derived from, the squashed angular velocity, the role,
   [sin] and [cos] of the rotation, friction, restitution. *)
let base_features
      spec
      ~role
      ~density
      ~position
      ~velocity
      ~inverse_mass
      ~inverse_inertia
      ~angular_velocity
      ~rotation
      ~friction
      ~restitution
  =
  let head =
    stack_columns
      [ Vec2.x position
      ; Vec2.y position
      ; Vec2.x velocity
      ; Vec2.y velocity
      ; inverse_mass
      ; inverse_inertia
      ; density
      ; Nx.tanh (Nx.div_s angular_velocity 10.)
      ]
  in
  let one_hot =
    Nx.cast (Nx.dtype position) (Nx.one_hot ~num_classes:spec.Spec.num_shape_roles role)
  in
  let tail = stack_columns [ Nx.sin rotation; Nx.cos rotation; friction; restitution ] in
  Nx.concatenate ~axis:1 [ head; one_hot; tail ]

let polygon_features
  : type s d.
    Spec.t
    -> (s, d) Body.b
    -> density:(float, s, d) Nx.t
    -> role:d Nx.int32_t
    -> (float, s, d) Nx.t
  =
  fun spec body ~density ~role ->
  let base =
    base_features
      spec
      ~role
      ~density
      ~position:body.position
      ~velocity:body.velocity
      ~inverse_mass:body.inverse_mass
      ~inverse_inertia:body.inverse_inertia
      ~angular_velocity:body.angular_velocity
      ~rotation:body.rotation
      ~friction:body.friction
      ~restitution:body.restitution
  in
  let count = num_rows body.rotation in
  let width = spec.Spec.max_vertices in
  let at = Nx.beside body.rotation in
  (* A vertex slot past the shape's own count holds [-1], which no real
     coordinate is, so a reader can tell padding from geometry. *)
  let slot = Nx.reshape [| 1; width |] (Nx.arange_at at Nx.int32 0 width 1) in
  let real = Nx.less slot (Nx.unsqueeze ~axes:[ 1 ] body.n_vertices) in
  let vertices =
    Nx.reshape
      [| count; 2 * width |]
      (Nx.where
         (Nx.unsqueeze ~axes:[ -1 ] real)
         body.vertices
         (Nx.full_like body.vertices (-1.)))
  in
  let extras =
    Nx.concatenate
      ~axis:1
      [ Vec2.zeros ~like:body.rotation [| count; 1 |]
      ; vertices
      ; Nx.reshape
          [| count; 1 |]
          (Vec2.indicator
             body.rotation
             (Nx.less_equal body.n_vertices (Nx.scalar_at at Nx.int32 3l)))
      ]
  in
  Nx.concatenate ~axis:1 [ base; extras ]

let circle_features
  : type s d.
    Spec.t
    -> (s, d) Body.b
    -> density:(float, s, d) Nx.t
    -> role:d Nx.int32_t
    -> (float, s, d) Nx.t
  =
  fun spec body ~density ~role ->
  let base =
    base_features
      spec
      ~role
      ~density
      ~position:body.position
      ~velocity:body.velocity
      ~inverse_mass:body.inverse_mass
      ~inverse_inertia:body.inverse_inertia
      ~angular_velocity:body.angular_velocity
      ~rotation:body.rotation
      ~friction:body.friction
      ~restitution:body.restitution
  in
  let count = num_rows body.rotation in
  let extras = stack_columns [ body.radius; Vec2.ones ~like:body.rotation [| count |] ] in
  Nx.concatenate ~axis:1 [ base; extras ]

(* A joint's [2J] rows: one from each side, so a relational model reads the pin
   from either body's point of view. Every motor and limit feature is zeroed on
   a fixed joint, which has an angle but no freedom. *)
let joint_features : type s d. Spec.t -> (s, d) State.s -> (float, s, d) Nx.t =
  fun spec t ->
  let joint = t.State.joint in
  let dt = Nx.dtype t.State.gravity in
  (* A movable joint keeps its motor and limit features; a fixed one's are
     zeroed, since the pin already holds its angle. *)
  let free =
    Nx.rsub_s 1. (Vec2.indicator t.State.gravity (Nx.less_s joint.is_fixed 0.5))
  in
  let limited = joint.limited in
  let limits =
    stack_columns
      [ Nx.mul (Nx.sin joint.min_rotation) limited
      ; Nx.mul (Nx.cos joint.min_rotation) limited
      ; Nx.mul (Nx.sin joint.max_rotation) limited
      ; Nx.mul (Nx.cos joint.max_rotation) limited
      ; Nx.mul (Nx.sub joint.min_rotation joint.rotation) limited
      ; Nx.mul (Nx.sub joint.max_rotation joint.rotation) limited
      ]
  in
  let binding =
    Nx.cast
      dt
      (Nx.one_hot ~num_classes:spec.Spec.num_motor_bindings t.State.binding.motor)
  in
  let one_way ~from ~to_ =
    let head =
      stack_columns
        [ joint.active
        ; joint.is_fixed
        ; Vec2.x from
        ; Vec2.y from
        ; Vec2.x to_
        ; Vec2.y to_
        ; Nx.sin joint.rotation
        ; Nx.cos joint.rotation
        ]
    in
    let motor =
      Nx.concatenate
        ~axis:1
        [ stack_columns [ joint.motor_speed; joint.motor_power; joint.motor_on; limited ]
        ; binding
        ; limits
        ]
    in
    Nx.concatenate ~axis:1 [ head; Nx.mul motor (Nx.unsqueeze ~axes:[ -1 ] free) ]
  in
  Nx.concatenate
    ~axis:0
    [ one_way ~from:joint.b_position ~to_:joint.a_position
    ; one_way ~from:joint.a_position ~to_:joint.b_position
    ]

let thruster_features : type s d. Spec.t -> (s, d) State.s -> (float, s, d) Nx.t =
  fun spec t ->
  let thruster = t.State.thruster in
  let dt = Nx.dtype t.State.gravity in
  let head =
    stack_columns [ thruster.active; Vec2.x thruster.position; Vec2.y thruster.position ]
  in
  let binding =
    Nx.cast
      dt
      (Nx.one_hot ~num_classes:spec.Spec.num_thruster_bindings t.State.binding.thruster)
  in
  let tail =
    stack_columns [ Nx.sin thruster.rotation; Nx.cos thruster.rotation; thruster.power ]
  in
  Nx.concatenate ~axis:1 [ head; binding; tail ]

(* {2:flat Flat and padded blocks}

   Both encodings concatenate the same four matrices: the kept polygon rows, the
   circles, the first direction block of the joints with the one-hot of each
   body's shape index, and the thrusters with the one-hot of their parent's. *)

let flat_blocks
  : type s d.
    Spec.t
    -> (s, d) State.s
    -> (float, s, d) Nx.t * (float, s, d) Nx.t * (float, s, d) Nx.t * (float, s, d) Nx.t
  =
  fun spec t ->
  let n = Spec.num_shapes spec in
  let dt = Nx.dtype t.State.gravity in
  let one_hot index = Nx.cast dt (Nx.one_hot ~num_classes:n index) in
  let polygons =
    zero_inactive
      (drop_walls
         spec
         (polygon_features
            spec
            t.State.polygon
            ~density:t.State.density.polygon
            ~role:t.State.role.polygon))
      (drop_walls spec t.State.polygon.active)
  in
  let circles =
    zero_inactive
      (circle_features
         spec
         t.State.circle
         ~density:t.State.density.circle
         ~role:t.State.role.circle)
      t.State.circle.active
  in
  let joints =
    let count = spec.Spec.num_joints in
    let indices = row_block 0 count (joint_indices t) in
    zero_inactive
      (Nx.concatenate
         ~axis:1
         [ row_block 0 count (joint_features spec t)
         ; one_hot (column_index 0 indices)
         ; one_hot (column_index 1 indices)
         ])
      (row_block 0 count t.State.joint.active)
  in
  let thrusters =
    zero_inactive
      (Nx.concatenate
         ~axis:1
         [ thruster_features spec t; one_hot t.State.thruster.object_index ])
      t.State.thruster.active
  in
  polygons, circles, joints, thrusters

let flat : type s d. Spec.t -> (s, d) State.s -> (float, s, d) Nx.t =
  fun spec t ->
  let polygons, circles, joints, thrusters = flat_blocks spec t in
  sanitise
    (Nx.concatenate
       ~axis:0
       [ Nx.reshape [| -1 |] polygons
       ; Nx.reshape [| -1 |] circles
       ; Nx.reshape [| -1 |] joints
       ; Nx.reshape [| -1 |] thrusters
       ; Nx.reshape [| 1 |] (gravity_y t)
       ])

let padded : type s d. Spec.t -> (s, d) State.s -> (float, s, d) Nx.t =
  fun spec t ->
  let like = t.State.gravity in
  let width = widest_width spec in
  let pad missing block =
    if missing = 0 then block else Nx.pad [| 0, 0; 0, missing |] 0. block
  in
  let polygons, circles, joints, thrusters = flat_blocks spec t in
  let count = num_kept_polygons spec in
  let rows =
    count + spec.Spec.num_circles + spec.Spec.num_joints + spec.Spec.num_thrusters
  in
  (* The trailing five columns are the entity's type, [0] polygon, [1] circle,
     [2] joint, [3] thruster, and the gravity. They come after the padding, so a
     reader finds them at the same place in every row. *)
  let types =
    Vec2.int32_const
      ~like
      (Array.concat
         [ Array.make count 0
         ; Array.make spec.Spec.num_circles 1
         ; Array.make spec.Spec.num_joints 2
         ; Array.make spec.Spec.num_thrusters 3
         ])
  in
  sanitise
    (Nx.concatenate
       ~axis:1
       [ Nx.concatenate
           ~axis:0
           [ pad (width - polygon_width spec) polygons
           ; pad (width - circle_width spec) circles
           ; pad (width - joint_block_width spec) joints
           ; pad (width - thruster_block_width spec) thrusters
           ]
       ; Nx.cast (Nx.dtype like) (Nx.one_hot ~num_classes:4 types)
       ; Nx.mul (Vec2.ones ~like [| rows; 1 |]) (gravity_y t)
       ])

(* {2:entity The entity encoding} *)

(* The four relational masks, on an axis before the pair: every active pair,
   the pairs the collision matrix leaves free, the pairs joined, and the pairs
   touching now. A pair is masked to true only when both its shapes are
   active. *)
let attention : type s d. Spec.t -> (s, d) State.s -> (float, s, d) Nx.t =
  fun spec t ->
  let like = t.State.gravity in
  let dt = Nx.dtype like in
  let at = Nx.beside like in
  let n = Spec.num_shapes spec in
  let active =
    Nx.greater_s
      (Nx.concatenate ~axis:0 [ t.State.polygon.active; t.State.circle.active ])
      0.5
  in
  let both =
    Nx.logical_and (Nx.unsqueeze ~axes:[ 1 ] active) (Nx.unsqueeze ~axes:[ 0 ] active)
  in
  let keep channel = Nx.logical_and both channel in
  let one_hop =
    let rows = 2 * spec.Spec.num_joints in
    let indices = joint_indices t in
    let joined =
      pair_matrix
        ~like
        ~n
        ~rows
        ~ia:(column_index 0 indices)
        ~ib:(column_index 1 indices)
        ~flag:(Vec2.ones ~like [| rows |])
    in
    (* No shape is joined to itself: the reference clears the [0, 0] entry after
       filling the joint pairs. The rows are both directions, so the mask is
       symmetric. *)
    keep
      (Nx.set
         [ Nx.I 0; Nx.I 0 ]
         (Nx.scalar_at at Nx.bool false)
         (Nx.greater_s joined 0.5))
  in
  let touching =
    let pairing = Pairing.create spec in
    let pair kind (manifold : (s, d) Contact.Manifold.m) total =
      let pairs = Pairing.shape_indices pairing kind in
      let rows = Array.length pairs in
      if rows = 0
      then total
      else
        Nx.add
          total
          (pair_matrix
             ~like
             ~n
             ~rows
             ~ia:(index_column ~like pairs fst)
             ~ib:(index_column ~like pairs snd)
             ~flag:(Nx.max ~axes:[ 1 ] manifold.active))
    in
    (* Every manifold carries a slot axis ([2] for polygon pairs, [1] for
       circle pairs), so [max ~axes:[ 1 ]] gives one [0/1] flag per pair. *)
    let total =
      pair `Polygon_polygon t.State.contact.polygon_polygon (Vec2.zeros ~like [| n; n |])
    in
    let total = pair `Circle_polygon t.State.contact.circle_polygon total in
    let total = pair `Circle_circle t.State.contact.circle_circle total in
    keep (Nx.greater_s total 0.5)
  in
  Nx.cast
    dt
    (Nx.stack
       ~axis:0
       [ keep (Nx.full_at at Nx.bool [| n; n |] true)
       ; keep (Nx.equal_s t.State.collision_matrix 0.)
       ; one_hop
       ; touching
       ])

let entity : type s d. Spec.t -> (s, d) State.s -> (s, d) Entity.e =
  fun spec t ->
  (* The four feature matrices are clipped and sanitised like the flat vector's;
     the masks and the two index arrays are flags and indices, which a clip
     could only corrupt. *)
  { Entity.polygons =
      sanitise
        (polygon_features
           spec
           t.State.polygon
           ~density:t.State.density.polygon
           ~role:t.State.role.polygon)
  ; circles =
      sanitise
        (circle_features
           spec
           t.State.circle
           ~density:t.State.density.circle
           ~role:t.State.role.circle)
  ; joints = sanitise (joint_features spec t)
  ; thrusters = sanitise (thruster_features spec t)
  ; polygon_mask = t.State.polygon.active
  ; circle_mask = t.State.circle.active
  ; joint_mask = Nx.concatenate ~axis:0 [ t.State.joint.active; t.State.joint.active ]
  ; thruster_mask = t.State.thruster.active
  ; joint_indices = joint_indices t
  ; thruster_indices = t.State.thruster.object_index
  ; attention = attention spec t
  }

let blind : type s d. Spec.t -> (s, d) State.s -> (float, s, d) Nx.t =
  fun spec t ->
  (* One-hot entries are already in [[0;1]], so the clip and the NaN replacement
     the other encodings end with are a no-op here; they run anyway so that the
     bound and the sanitising are one rule for every encoding. *)
  sanitise
    (Nx.cast
       (Nx.dtype t.State.gravity)
       (Nx.one_hot ~num_classes:(spec.Spec.max_timesteps + 1) t.State.timestep))

(* {2:interface} *)

let shape (kind : kind) spec =
  let num_polygons = spec.Spec.num_polygons in
  let num_circles = spec.Spec.num_circles in
  let num_joints = spec.Spec.num_joints in
  let num_thrusters = spec.Spec.num_thrusters in
  let num_shapes = Spec.num_shapes spec in
  match kind with
  | `Pixels ->
    let width, height = Pixel.image_size spec in
    Pixels ([| width; height; 3 |], [| 1 |])
  | `Symbolic_flat ->
    Tensor
      [| (num_kept_polygons spec * polygon_width spec)
         + (num_circles * circle_width spec)
         + (num_joints * joint_block_width spec)
         + (num_thrusters * thruster_block_width spec)
         + 1
      |]
  | `Symbolic_flat_padded ->
    Tensor
      [| num_kept_polygons spec + num_circles + num_joints + num_thrusters
       ; widest_width spec + 5
      |]
  | `Symbolic_entity ->
    Entity
      [ "polygons", [| num_polygons; polygon_width spec |]
      ; "circles", [| num_circles; circle_width spec |]
      ; "joints", [| 2 * num_joints; joint_width spec |]
      ; "thrusters", [| num_thrusters; thruster_width spec |]
      ; "polygon_mask", [| num_polygons |]
      ; "circle_mask", [| num_circles |]
      ; "joint_mask", [| 2 * num_joints |]
      ; "thruster_mask", [| num_thrusters |]
      ; "joint_indices", [| 2 * num_joints; 2 |]
      ; "thruster_indices", [| num_thrusters |]
      ; "attention", [| 4; num_shapes; num_shapes |]
      ]
  | `Blind -> Tensor [| spec.Spec.max_timesteps + 1 |]

let get : type s d. kind -> Spec.t -> (s, d) State.s -> (s, d) v =
  fun kind spec t ->
  match kind with
  | `Pixels ->
    Pixels
      { image = sanitise (Pixel.render spec t)
      ; global_info = Nx.reshape [| 1 |] (gravity_y t)
      }
  | `Symbolic_flat -> Tensor (flat spec t)
  | `Symbolic_flat_padded -> Tensor (padded spec t)
  | `Symbolic_entity -> Entity (entity spec t)
  | `Blind -> Tensor (blind spec t)
