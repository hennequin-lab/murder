(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The schema is doc/notes/04-levels-eval.md §1.3–1.9, and this module is the
   only place that knows it: the member names, their order and the number class
   each one is written in.

   [flax.serialization] writes a tuple, or an array that reaches it as a leaf,
   as an object keyed by the stringified index: a 2-vector is
   [{"0": x, "1": y}] and a vertex list is a two-level object. The exporter
   builds the per-entity arrays itself — bodies, joints, thrusters, manifolds —
   as Python lists and state-dicts only their leaves, so those are plain JSON
   arrays in all 74 shipped files. {!elements} reads either spelling; the
   reference's own reader accepts both too (§1.3). *)

let fail fmt = Printf.ksprintf invalid_arg fmt

let elements field value =
  match value with
  | Json.List items -> items
  | Json.Object members -> List.map snd members
  | _ -> fail "kinetix: Level_io: %s: expected an array or an index-keyed object" field

let pair field value =
  match elements field value with
  | [ x; y ] -> Json.float x, Json.float y
  | items ->
    fail "kinetix: Level_io: %s: expected 2 numbers, got %d" field (List.length items)

let pairs field value = List.map (pair field) (elements field value)

let flatten_pairs pairs =
  let flat = Array.make (2 * Array.length pairs) 0. in
  Array.iteri
    (fun i (x, y) ->
       flat.(2 * i) <- x;
       flat.((2 * i) + 1) <- y)
    pairs;
  flat

(* A file stores exactly its capacity: there is no padding beyond the trailing
   inactive slots, so a length that disagrees with [static_env_params] is a file
   written for a different capacity, and its slots would mean something else. *)
let expect_length ~field ~of_ ~want items =
  let got = List.length items in
  if got <> want
  then
    fail
      "kinetix: Level_io.read_string: %s has %d records, but %s is %d"
      field
      got
      of_
      want

(* {1:reading One record of each entity} *)

(* A body and a circle are the same 16 members: the file carries the fields that
   do not apply at junk values, which are read back verbatim (a circle's
   [n_vertices], a polygon's [radius]). *)
type body_row =
  { position : float * float
  ; rotation : float
  ; velocity : float * float
  ; angular_velocity : float
  ; inverse_mass : float
  ; inverse_inertia : float
  ; friction : float
  ; restitution : float
  ; collision_mode : int
  ; active : bool
  ; n_vertices : int
  ; vertices : float array
  ; radius : float
  ; role : int
  ; density : float
  }

let body_row ~container ~max_vertices k value : body_row =
  let at name = Printf.sprintf "%s[%d].%s" container k name in
  let vec name = pair (at name) (Json.get name value) in
  let num name = Json.float (Json.get name value) in
  let int name = Json.int (Json.get name value) in
  let flag name = Json.bool (Json.get name value) in
  let vertices =
    let rows = pairs (at "vertices") (Json.get "vertices" value) in
    let count = List.length rows in
    if count > max_vertices
    then
      fail
        "kinetix: Level_io.read_string: %s: %d vertex rows, max_polygon_vertices is %d"
        (at "vertices")
        count
        max_vertices;
    let flat = Array.make (2 * max_vertices) 0. in
    List.iteri
      (fun j (x, y) ->
         if j < max_vertices
         then (
           flat.(2 * j) <- x;
           flat.((2 * j) + 1) <- y))
      rows;
    flat
  in
  { position = vec "position"
  ; rotation = num "rotation"
  ; velocity = vec "velocity"
  ; angular_velocity = num "angular_velocity"
  ; inverse_mass = num "inverse_mass"
  ; inverse_inertia = num "inverse_inertia"
  ; friction = num "friction"
  ; restitution = num "restitution"
  ; collision_mode = int "collision_mode"
  ; active = flag "active"
  ; n_vertices = int "n_vertices"
  ; vertices
  ; radius = num "radius"
  ; role = int "role"
  ; density = num "density"
  }

type joint_row =
  { a_index : int
  ; b_index : int
  ; a_position : float * float
  ; b_position : float * float
  ; global_position : float * float
  ; joint_active : bool
  ; acc_impulse : float * float
  ; acc_angular_impulse : float
  ; motor_speed : float
  ; motor_power : float
  ; motor_on : bool
  ; limited : bool
  ; min_rotation : float
  ; max_rotation : float
  ; is_fixed : bool
  ; relative_rotation : float
  ; motor_binding : int
  }

let joint_row ~container k value : joint_row =
  let at name = Printf.sprintf "%s[%d].%s" container k name in
  let vec name = pair (at name) (Json.get name value) in
  let num name = Json.float (Json.get name value) in
  let int name = Json.int (Json.get name value) in
  let flag name = Json.bool (Json.get name value) in
  { a_index = int "a_index"
  ; b_index = int "b_index"
  ; a_position = vec "a_relative_pos"
  ; b_position = vec "b_relative_pos"
  ; global_position = vec "global_position"
  ; joint_active = flag "active"
  ; acc_impulse = vec "acc_impulse"
  ; acc_angular_impulse = num "acc_r_impulse"
  ; motor_speed = num "motor_speed"
  ; motor_power = num "motor_power"
  ; motor_on = flag "motor_on"
  ; limited = flag "motor_has_joint_limits"
  ; min_rotation = num "min_rotation"
  ; max_rotation = num "max_rotation"
  ; is_fixed = flag "is_fixed_joint"
  ; relative_rotation = num "rotation"
  ; motor_binding = int "motor_binding"
  }

type thruster_row =
  { object_index : int
  ; nozzle : float * float
  ; direction : float
  ; power : float
  ; nozzle_global : float * float
  ; thruster_active : bool
  ; thruster_binding : int
  }

let thruster_row ~container k value : thruster_row =
  let at name = Printf.sprintf "%s[%d].%s" container k name in
  let vec name = pair (at name) (Json.get name value) in
  let num name = Json.float (Json.get name value) in
  let int name = Json.int (Json.get name value) in
  let flag name = Json.bool (Json.get name value) in
  { object_index = int "object_index"
  ; nozzle = vec "relative_position"
  ; direction = num "rotation"
  ; power = num "power"
  ; nozzle_global = vec "global_position"
  ; thruster_active = flag "active"
  ; thruster_binding = int "thruster_binding"
  }

type manifold_row =
  { normal : float * float
  ; penetration : float
  ; contact_point : float * float
  ; manifold_active : bool
  ; acc_normal : float
  ; acc_tangent : float
  ; restitution_target : float
  }

let manifold_row ~container k value : manifold_row =
  let at name = Printf.sprintf "%s[%d].%s" container k name in
  let vec name = pair (at name) (Json.get name value) in
  let num name = Json.float (Json.get name value) in
  let flag name = Json.bool (Json.get name value) in
  { normal = vec "normal"
  ; penetration = num "penetration"
  ; contact_point = vec "collision_point"
  ; manifold_active = flag "active"
  ; acc_normal = num "acc_impulse_normal"
  ; acc_tangent = num "acc_impulse_tangent"
  ; restitution_target = num "restitution_velocity_target"
  }

(* {1:reading One whole array} *)

let float_flag flag = if flag then 1. else 0.

let read_bodies dt ~container ~max_vertices items =
  let rows = Array.of_list (List.mapi (body_row ~container ~max_vertices) items) in
  let n = Array.length rows in
  let column f = Array.map f rows in
  let body =
    { Body.position =
        Nx.create dt [| n; 2 |] (flatten_pairs (column (fun r -> r.position)))
    ; rotation = Nx.create dt [| n |] (column (fun r -> r.rotation))
    ; velocity = Nx.create dt [| n; 2 |] (flatten_pairs (column (fun r -> r.velocity)))
    ; angular_velocity = Nx.create dt [| n |] (column (fun r -> r.angular_velocity))
    ; inverse_mass = Nx.create dt [| n |] (column (fun r -> r.inverse_mass))
    ; inverse_inertia = Nx.create dt [| n |] (column (fun r -> r.inverse_inertia))
    ; friction = Nx.create dt [| n |] (column (fun r -> r.friction))
    ; restitution = Nx.create dt [| n |] (column (fun r -> r.restitution))
    ; collision_mode =
        Nx.create Nx.int32 [| n |] (column (fun r -> Int32.of_int r.collision_mode))
    ; active = Nx.create dt [| n |] (column (fun r -> float_flag r.active))
    ; n_vertices =
        Nx.create Nx.int32 [| n |] (column (fun r -> Int32.of_int r.n_vertices))
    ; vertices =
        Nx.create
          dt
          [| n; max_vertices; 2 |]
          (Array.concat (Array.to_list (column (fun r -> r.vertices))))
    ; radius = Nx.create dt [| n |] (column (fun r -> r.radius))
    }
  in
  let roles = Nx.create Nx.int32 [| n |] (column (fun r -> Int32.of_int r.role)) in
  let densities = Nx.create dt [| n |] (column (fun r -> r.density)) in
  body, roles, densities

let read_joints dt ~container items =
  let rows = Array.of_list (List.mapi (joint_row ~container) items) in
  let n = Array.length rows in
  let column f = Array.map f rows in
  let joints =
    { Joint.a_index =
        Nx.create Nx.int32 [| n |] (column (fun r -> Int32.of_int r.a_index))
    ; b_index = Nx.create Nx.int32 [| n |] (column (fun r -> Int32.of_int r.b_index))
    ; a_position =
        Nx.create dt [| n; 2 |] (flatten_pairs (column (fun r -> r.a_position)))
    ; b_position =
        Nx.create dt [| n; 2 |] (flatten_pairs (column (fun r -> r.b_position)))
    ; global_position =
        Nx.create dt [| n; 2 |] (flatten_pairs (column (fun r -> r.global_position)))
    ; active = Nx.create dt [| n |] (column (fun r -> float_flag r.joint_active))
    ; acc_impulse =
        Nx.create dt [| n; 2 |] (flatten_pairs (column (fun r -> r.acc_impulse)))
    ; acc_angular_impulse = Nx.create dt [| n |] (column (fun r -> r.acc_angular_impulse))
    ; motor_speed = Nx.create dt [| n |] (column (fun r -> r.motor_speed))
    ; motor_power = Nx.create dt [| n |] (column (fun r -> r.motor_power))
    ; motor_on = Nx.create dt [| n |] (column (fun r -> float_flag r.motor_on))
    ; limited = Nx.create dt [| n |] (column (fun r -> float_flag r.limited))
    ; min_rotation = Nx.create dt [| n |] (column (fun r -> r.min_rotation))
    ; max_rotation = Nx.create dt [| n |] (column (fun r -> r.max_rotation))
    ; is_fixed = Nx.create dt [| n |] (column (fun r -> float_flag r.is_fixed))
    ; rotation = Nx.create dt [| n |] (column (fun r -> r.relative_rotation))
    }
  in
  let motor =
    Nx.create Nx.int32 [| n |] (column (fun r -> Int32.of_int r.motor_binding))
  in
  joints, motor

let read_thrusters dt ~container items =
  let rows = Array.of_list (List.mapi (thruster_row ~container) items) in
  let n = Array.length rows in
  let column f = Array.map f rows in
  let thrusters =
    { Thruster.object_index =
        Nx.create Nx.int32 [| n |] (column (fun r -> Int32.of_int r.object_index))
    ; position = Nx.create dt [| n; 2 |] (flatten_pairs (column (fun r -> r.nozzle)))
    ; rotation = Nx.create dt [| n |] (column (fun r -> r.direction))
    ; power = Nx.create dt [| n |] (column (fun r -> r.power))
    ; global_position =
        Nx.create dt [| n; 2 |] (flatten_pairs (column (fun r -> r.nozzle_global)))
    ; active = Nx.create dt [| n |] (column (fun r -> float_flag r.thruster_active))
    }
  in
  let binding =
    Nx.create Nx.int32 [| n |] (column (fun r -> Int32.of_int r.thruster_binding))
  in
  thrusters, binding

(* [items] is the flat list the file stores. A polygon pair carries two
   manifolds, so the rr array is [2 * nrr] records reshaped to [nrr; 2; …]. *)
let read_manifolds dt ~container ~count ~slots items =
  let rows = Array.of_list (List.mapi (manifold_row ~container) items) in
  let column f = Array.map f rows in
  { Contact.Manifold.normal =
      Nx.create dt [| count; slots; 2 |] (flatten_pairs (column (fun r -> r.normal)))
  ; penetration = Nx.create dt [| count; slots |] (column (fun r -> r.penetration))
  ; point =
      Nx.create
        dt
        [| count; slots; 2 |]
        (flatten_pairs (column (fun r -> r.contact_point)))
  ; active =
      Nx.create dt [| count; slots |] (column (fun r -> float_flag r.manifold_active))
  ; acc_normal = Nx.create dt [| count; slots |] (column (fun r -> r.acc_normal))
  ; acc_tangent = Nx.create dt [| count; slots |] (column (fun r -> r.acc_tangent))
  ; restitution_target =
      Nx.create dt [| count; slots |] (column (fun r -> r.restitution_target))
  }

let read_params dt value =
  let scalar name = Nx.scalar dt (Json.float (Json.get name value)) in
  { Params.physics =
      { Params.Physics.dt = scalar "dt"
      ; slop = scalar "slop"
      ; baumgarte_joint_v = scalar "baumgarte_coefficient_joints_v"
      ; baumgarte_joint_p = scalar "baumgarte_coefficient_joints_p"
      ; baumgarte_fixed_joint_v = scalar "baumgarte_coefficient_fjoint_av"
      ; baumgarte_joint_limit_v = scalar "baumgarte_coefficient_rjoint_limit_av"
      ; baumgarte_collision = scalar "baumgarte_coefficient_collision"
      ; joint_stiffness = scalar "joint_stiffness"
      ; clip_position = scalar "clip_position"
      ; clip_velocity = scalar "clip_velocity"
      ; clip_angular_velocity = scalar "clip_angular_velocity"
      ; base_motor_speed = scalar "base_motor_speed"
      ; base_motor_power = scalar "base_motor_power"
      ; base_thruster_power = scalar "base_thruster_power"
      ; motor_decay = scalar "motor_decay_coefficient"
      ; motor_joint_limit = scalar "motor_joint_limit"
      ; base_friction = scalar "base_friction"
      }
  ; task = { Params.Task.dense_reward_scale = scalar "dense_reward_scale" }
  }

let read_string dtype text =
  let root = Json.parse text in
  let env_state = Json.get "env_state" root in
  let env_params = Json.get "env_params" root in
  let static = Json.get "static_env_params" root in
  (* [screen_dim] and [downscale] are not read: the reference replaces both with
     its own defaults after loading them (§1.5), so [Spec.default]'s win and two
     capacities of one size produce the same shaped observation. *)
  let spec =
    let default = Spec.default in
    { default with
      Spec.num_polygons = Json.int (Json.get "num_polygons" static)
    ; num_circles = Json.int (Json.get "num_circles" static)
    ; num_joints = Json.int (Json.get "num_joints" static)
    ; num_thrusters = Json.int (Json.get "num_thrusters" static)
    ; max_vertices = Json.int (Json.get "max_polygon_vertices" static)
    ; num_static_fixated = Json.int (Json.get "num_static_fixated_polys" static)
    ; num_motor_bindings = Json.int (Json.get "num_motor_bindings" static)
    ; num_thruster_bindings = Json.int (Json.get "num_thruster_bindings" static)
    ; num_shape_roles = Json.int (Json.get "num_shape_roles" env_params)
    ; max_timesteps = Json.int (Json.get "max_timesteps" env_params)
    ; frame_skip = Json.int (Json.get "frame_skip" static)
    ; solver_iterations = Json.int (Json.get "num_solver_iterations" static)
    ; solver_batch = Json.int (Json.get "solver_batch_size" static)
    ; warm_start = Json.bool (Json.get "do_warm_starting" static)
    ; pixels_per_unit = Json.int (Json.get "pixels_per_unit" env_params)
    ; max_shape_size = Json.float (Json.get "max_shape_size" static)
    }
  in
  let rr, cr, cc = Spec.num_manifolds spec in
  let polygons = elements "env_state.polygon" (Json.get "polygon" env_state) in
  let circles = elements "env_state.circle" (Json.get "circle" env_state) in
  let joints = elements "env_state.joint" (Json.get "joint" env_state) in
  let thrusters = elements "env_state.thruster" (Json.get "thruster" env_state) in
  let polygon_pairs =
    elements "env_state.acc_rr_manifolds" (Json.get "acc_rr_manifolds" env_state)
  in
  let circle_pairs =
    elements "env_state.acc_cr_manifolds" (Json.get "acc_cr_manifolds" env_state)
  in
  let circle_circles =
    elements "env_state.acc_cc_manifolds" (Json.get "acc_cc_manifolds" env_state)
  in
  expect_length
    ~field:"env_state.polygon"
    ~of_:"num_polygons"
    ~want:spec.Spec.num_polygons
    polygons;
  expect_length
    ~field:"env_state.circle"
    ~of_:"num_circles"
    ~want:spec.Spec.num_circles
    circles;
  expect_length
    ~field:"env_state.joint"
    ~of_:"num_joints"
    ~want:spec.Spec.num_joints
    joints;
  expect_length
    ~field:"env_state.thruster"
    ~of_:"num_thrusters"
    ~want:spec.Spec.num_thrusters
    thrusters;
  expect_length
    ~field:"env_state.acc_rr_manifolds"
    ~of_:"2 * the polygon pairs"
    ~want:(2 * rr)
    polygon_pairs;
  expect_length
    ~field:"env_state.acc_cr_manifolds"
    ~of_:"the circle-polygon pairs"
    ~want:cr
    circle_pairs;
  expect_length
    ~field:"env_state.acc_cc_manifolds"
    ~of_:"the circle pairs"
    ~want:cc
    circle_circles;
  expect_length
    ~field:"env_state.collision_matrix"
    ~of_:"num_shapes"
    ~want:(Spec.num_shapes spec)
    (elements "env_state.collision_matrix" (Json.get "collision_matrix" env_state));
  let max_vertices = spec.Spec.max_vertices in
  let polygon, polygon_roles, polygon_densities =
    read_bodies dtype ~container:"env_state.polygon" ~max_vertices polygons
  in
  let circle, circle_roles, circle_densities =
    read_bodies dtype ~container:"env_state.circle" ~max_vertices circles
  in
  let joint, motor = read_joints dtype ~container:"env_state.joint" joints in
  let thruster, thruster_binding =
    read_thrusters dtype ~container:"env_state.thruster" thrusters
  in
  let contact =
    { Contact.polygon_polygon =
        read_manifolds
          dtype
          ~container:"env_state.acc_rr_manifolds"
          ~count:rr
          ~slots:2
          polygon_pairs
    ; circle_polygon =
        read_manifolds
          dtype
          ~container:"env_state.acc_cr_manifolds"
          ~count:cr
          ~slots:1
          circle_pairs
    ; circle_circle =
        read_manifolds
          dtype
          ~container:"env_state.acc_cc_manifolds"
          ~count:cc
          ~slots:1
          circle_circles
    }
  in
  let gravity = pair "env_state.gravity" (Json.get "gravity" env_state) in
  (* [timestep] and [last_distance] are never written, so they take
     [State.create]'s [0] and [-1] whatever the file says (§1.6). *)
  let empty = State.create dtype spec in
  let state =
    { empty with
      State.polygon
    ; circle
    ; joint
    ; thruster
    ; contact
    ; gravity = Nx.create dtype [| 2 |] [| fst gravity; snd gravity |]
    ; role =
        { State.Role.polygon = polygon_roles
        ; circle = circle_roles
        ; polygon_highlighted = empty.State.role.State.Role.polygon_highlighted
        ; circle_highlighted = empty.State.role.State.Role.circle_highlighted
        }
    ; density = { State.Density.polygon = polygon_densities; circle = circle_densities }
    ; binding =
        { State.Binding.motor
        ; thruster = thruster_binding
        ; motor_auto = empty.State.binding.State.Binding.motor_auto
        }
    }
  in
  (* The stored matrix is a derived value the reference overwrites on load
     (§1.6.4), so it is read for its length only and recomputed here. *)
  let state = { state with State.collision_matrix = State.collision_matrix state } in
  let params = read_params dtype env_params in
  (* No [Level.validate]: a file whose stored mass has drifted from its geometry
     still reads, because that is what the reference does, and a caller that
     cares calls {!Level.validate} itself. *)
  { Level.spec; params; state }

let read dtype path =
  read_string dtype (Stdlib.In_channel.with_open_bin path Stdlib.In_channel.input_all)

(* {1:writing} *)

let json_xy x =
  Json.Object [ "0", Json.Float (Nx.item [ 0 ] x); "1", Json.Float (Nx.item [ 1 ] x) ]

let json_flag x = Json.Bool (not (Float.equal x 0.))
let json_index (x : int32) = Json.Int (Int32.to_int x)

(* The reference's [max_shape_size] and its three clip values are Python ints
   when the number is whole — [15] and [2], not [15.0] and [2.0] — and floats
   otherwise. Every other float-valued field is always a float literal, which
   is what [json.dumps] of a Python float gives. *)
let json_integral x =
  if Float.is_integer x then Json.Int (int_of_float x) else Json.Float x

let json_vertices ~max_vertices vertices k =
  Json.Object
    (List.init max_vertices (fun j -> string_of_int j, json_xy (Nx.get [ k; j ] vertices)))

let body_json ~max_vertices ~role ~density body k =
  Json.Object
    [ "position", json_xy (Nx.get [ k ] body.Body.position)
    ; "rotation", Json.Float (Nx.item [ k ] body.Body.rotation)
    ; "velocity", json_xy (Nx.get [ k ] body.Body.velocity)
    ; "angular_velocity", Json.Float (Nx.item [ k ] body.Body.angular_velocity)
    ; "inverse_mass", Json.Float (Nx.item [ k ] body.Body.inverse_mass)
    ; "inverse_inertia", Json.Float (Nx.item [ k ] body.Body.inverse_inertia)
    ; "friction", Json.Float (Nx.item [ k ] body.Body.friction)
    ; "restitution", Json.Float (Nx.item [ k ] body.Body.restitution)
    ; "collision_mode", json_index (Nx.item [ k ] body.Body.collision_mode)
    ; "active", json_flag (Nx.item [ k ] body.Body.active)
    ; "n_vertices", json_index (Nx.item [ k ] body.Body.n_vertices)
    ; "vertices", json_vertices ~max_vertices body.Body.vertices k
    ; "radius", Json.Float (Nx.item [ k ] body.Body.radius)
    ; "role", json_index (Nx.item [ k ] role)
    ; "density", Json.Float (Nx.item [ k ] density)
      (* The editor's selection is not the level: a read clears it, so a write
         records it cleared. *)
    ; "highlighted", Json.Bool false
    ]

let joint_json joint binding k =
  Json.Object
    [ "a_index", json_index (Nx.item [ k ] joint.Joint.a_index)
    ; "b_index", json_index (Nx.item [ k ] joint.Joint.b_index)
    ; "a_relative_pos", json_xy (Nx.get [ k ] joint.Joint.a_position)
    ; "b_relative_pos", json_xy (Nx.get [ k ] joint.Joint.b_position)
    ; "global_position", json_xy (Nx.get [ k ] joint.Joint.global_position)
    ; "active", json_flag (Nx.item [ k ] joint.Joint.active)
    ; "acc_impulse", json_xy (Nx.get [ k ] joint.Joint.acc_impulse)
    ; "acc_r_impulse", Json.Float (Nx.item [ k ] joint.Joint.acc_angular_impulse)
    ; "motor_speed", Json.Float (Nx.item [ k ] joint.Joint.motor_speed)
    ; "motor_power", Json.Float (Nx.item [ k ] joint.Joint.motor_power)
    ; "motor_on", json_flag (Nx.item [ k ] joint.Joint.motor_on)
    ; "motor_has_joint_limits", json_flag (Nx.item [ k ] joint.Joint.limited)
    ; "min_rotation", Json.Float (Nx.item [ k ] joint.Joint.min_rotation)
    ; "max_rotation", Json.Float (Nx.item [ k ] joint.Joint.max_rotation)
    ; "is_fixed_joint", json_flag (Nx.item [ k ] joint.Joint.is_fixed)
    ; "rotation", Json.Float (Nx.item [ k ] joint.Joint.rotation)
      (* The channel is [State.Binding.motor], the array the environment owns.
         The per-joint field is redundant, so it is written from that array. *)
    ; "motor_binding", json_index (Nx.item [ k ] binding.State.Binding.motor)
    ]

let thruster_json thruster binding k =
  Json.Object
    [ "object_index", json_index (Nx.item [ k ] thruster.Thruster.object_index)
    ; "relative_position", json_xy (Nx.get [ k ] thruster.Thruster.position)
    ; "rotation", Json.Float (Nx.item [ k ] thruster.Thruster.rotation)
    ; "power", Json.Float (Nx.item [ k ] thruster.Thruster.power)
    ; "global_position", json_xy (Nx.get [ k ] thruster.Thruster.global_position)
    ; "active", json_flag (Nx.item [ k ] thruster.Thruster.active)
    ; "thruster_binding", json_index (Nx.item [ k ] binding.State.Binding.thruster)
    ]

let manifold_json manifold i slot =
  Json.Object
    [ "normal", json_xy (Nx.get [ i; slot ] manifold.Contact.Manifold.normal)
    ; ( "penetration"
      , Json.Float (Nx.item [ i; slot ] manifold.Contact.Manifold.penetration) )
    ; "collision_point", json_xy (Nx.get [ i; slot ] manifold.Contact.Manifold.point)
    ; "active", json_flag (Nx.item [ i; slot ] manifold.Contact.Manifold.active)
    ; ( "acc_impulse_normal"
      , Json.Float (Nx.item [ i; slot ] manifold.Contact.Manifold.acc_normal) )
    ; ( "acc_impulse_tangent"
      , Json.Float (Nx.item [ i; slot ] manifold.Contact.Manifold.acc_tangent) )
    ; ( "restitution_velocity_target"
      , Json.Float (Nx.item [ i; slot ] manifold.Contact.Manifold.restitution_target) )
    ]

(* A polygon pair writes its two manifolds one after the other (§1.6.5). *)
let manifolds_json manifold ~count ~slots =
  Json.List
    (List.concat
       (List.init count (fun i ->
          List.init slots (fun slot -> manifold_json manifold i slot))))

let collision_matrix_json matrix =
  let n = (Nx.shape matrix).(0) in
  Json.Object
    (List.init n (fun i ->
       ( string_of_int i
       , Json.Object
           (List.init n (fun j -> string_of_int j, json_flag (Nx.item [ i; j ] matrix))) )))

let env_params_json spec physics task =
  let scalar value = Json.Float (Nx.item [] value) in
  Json.Object
    [ "dt", scalar physics.Params.Physics.dt
    ; "slop", scalar physics.Params.Physics.slop
    ; "baumgarte_coefficient_joints_v", scalar physics.Params.Physics.baumgarte_joint_v
    ; "baumgarte_coefficient_joints_p", scalar physics.Params.Physics.baumgarte_joint_p
    ; ( "baumgarte_coefficient_fjoint_av"
      , scalar physics.Params.Physics.baumgarte_fixed_joint_v )
    ; ( "baumgarte_coefficient_rjoint_limit_av"
      , scalar physics.Params.Physics.baumgarte_joint_limit_v )
    ; "baumgarte_coefficient_collision", scalar physics.Params.Physics.baumgarte_collision
    ; "joint_stiffness", scalar physics.Params.Physics.joint_stiffness
    ; "clip_position", json_integral (Nx.item [] physics.Params.Physics.clip_position)
    ; "clip_velocity", json_integral (Nx.item [] physics.Params.Physics.clip_velocity)
    ; ( "clip_angular_velocity"
      , json_integral (Nx.item [] physics.Params.Physics.clip_angular_velocity) )
    ; "base_motor_speed", scalar physics.Params.Physics.base_motor_speed
    ; "base_motor_power", scalar physics.Params.Physics.base_motor_power
    ; "base_thruster_power", scalar physics.Params.Physics.base_thruster_power
    ; "motor_decay_coefficient", scalar physics.Params.Physics.motor_decay
    ; "motor_joint_limit", scalar physics.Params.Physics.motor_joint_limit
    ; "base_friction", scalar physics.Params.Physics.base_friction
    ; "max_timesteps", Json.Int spec.Spec.max_timesteps
    ; "pixels_per_unit", Json.Int spec.Spec.pixels_per_unit
    ; "dense_reward_scale", scalar task.Params.Task.dense_reward_scale
    ; "num_shape_roles", Json.Int spec.Spec.num_shape_roles
    ]

let static_env_params_json spec =
  let width, height = spec.Spec.screen in
  Json.Object
    [ "num_polygons", Json.Int spec.Spec.num_polygons
    ; "num_circles", Json.Int spec.Spec.num_circles
    ; "num_joints", Json.Int spec.Spec.num_joints
    ; "num_thrusters", Json.Int spec.Spec.num_thrusters
    ; "max_polygon_vertices", Json.Int spec.Spec.max_vertices
    ; "num_solver_iterations", Json.Int spec.Spec.solver_iterations
    ; "solver_batch_size", Json.Int spec.Spec.solver_batch
    ; "do_warm_starting", Json.Bool spec.Spec.warm_start
    ; "num_static_fixated_polys", Json.Int spec.Spec.num_static_fixated
    ; "screen_dim", Json.Object [ "0", Json.Int width; "1", Json.Int height ]
    ; "downscale", Json.Int spec.Spec.downscale
    ; "frame_skip", Json.Int spec.Spec.frame_skip
    ; "max_shape_size", json_integral spec.Spec.max_shape_size
    ; "num_motor_bindings", Json.Int spec.Spec.num_motor_bindings
    ; "num_thruster_bindings", Json.Int spec.Spec.num_thruster_bindings
    ]

(* The parameters are stored as tensors at the level's dtype, which is
   [float32] for the shipped files, while the files record float64 literals. A
   round trip of one of those files therefore reproduces [env_state] and
   [static_env_params] literally and differs in [env_params] by float32
   rounding — [1/60] is written [0.016666668], not [0.016666666666666666]. *)
let write_string l =
  let spec = l.Level.spec in
  let state = l.Level.state in
  let max_vertices = spec.Spec.max_vertices in
  let bodies body role density count =
    Json.List (List.init count (fun k -> body_json ~max_vertices ~role ~density body k))
  in
  let rr, cr, cc = Spec.num_manifolds spec in
  let env_state =
    Json.Object
      [ ( "polygon"
        , bodies
            state.State.polygon
            state.State.role.State.Role.polygon
            state.State.density.State.Density.polygon
            spec.Spec.num_polygons )
      ; ( "circle"
        , bodies
            state.State.circle
            state.State.role.State.Role.circle
            state.State.density.State.Density.circle
            spec.Spec.num_circles )
      ; ( "joint"
        , Json.List
            (List.init spec.Spec.num_joints (fun k ->
               joint_json state.State.joint state.State.binding k)) )
      ; ( "thruster"
        , Json.List
            (List.init spec.Spec.num_thrusters (fun k ->
               thruster_json state.State.thruster state.State.binding k)) )
      ; "collision_matrix", collision_matrix_json (State.collision_matrix state)
      ; ( "acc_rr_manifolds"
        , manifolds_json state.State.contact.Contact.polygon_polygon ~count:rr ~slots:2 )
      ; ( "acc_cr_manifolds"
        , manifolds_json state.State.contact.Contact.circle_polygon ~count:cr ~slots:1 )
      ; ( "acc_cc_manifolds"
        , manifolds_json state.State.contact.Contact.circle_circle ~count:cc ~slots:1 )
      ; "gravity", json_xy state.State.gravity
      ]
  in
  Json.to_string
    (Json.Object
       [ "env_state", env_state
       ; ( "env_params"
         , env_params_json spec l.Level.params.Params.physics l.Level.params.Params.task )
       ; "static_env_params", static_env_params_json spec
       ])

(* Neither [Sys] nor the standard library makes a directory and its parents, and
   the library does not depend on [unix]. A directory that appears between the
   check and the call is not an error, so [EEXIST] is ignored. *)
let rec make_dirs dir =
  if Sys.file_exists dir || dir = Filename.current_dir_name
  then ()
  else (
    make_dirs (Filename.dirname dir);
    try Sys.mkdir dir 0o755 with
    | Sys_error _ -> ())

let write path l =
  let text = write_string l in
  make_dirs (Filename.dirname path);
  let channel = open_out_bin path in
  Fun.protect
    ~finally:(fun () -> close_out_noerr channel)
    (fun () -> output_string channel text)

(* {1:expand} *)

let copy_slots ~slots dst src =
  let rec loop k acc =
    if k >= slots then acc else loop (k + 1) (Nx.set [ Nx.I k ] (Nx.get [ k ] src) acc)
  in
  loop 0 dst

let copy_body ~slots (dst : ('s, 'd) Body.b) (src : ('s, 'd) Body.b) =
  { Body.position = copy_slots ~slots dst.Body.position src.Body.position
  ; rotation = copy_slots ~slots dst.Body.rotation src.Body.rotation
  ; velocity = copy_slots ~slots dst.Body.velocity src.Body.velocity
  ; angular_velocity =
      copy_slots ~slots dst.Body.angular_velocity src.Body.angular_velocity
  ; inverse_mass = copy_slots ~slots dst.Body.inverse_mass src.Body.inverse_mass
  ; inverse_inertia = copy_slots ~slots dst.Body.inverse_inertia src.Body.inverse_inertia
  ; friction = copy_slots ~slots dst.Body.friction src.Body.friction
  ; restitution = copy_slots ~slots dst.Body.restitution src.Body.restitution
  ; collision_mode = copy_slots ~slots dst.Body.collision_mode src.Body.collision_mode
  ; active = copy_slots ~slots dst.Body.active src.Body.active
  ; n_vertices = copy_slots ~slots dst.Body.n_vertices src.Body.n_vertices
  ; vertices = copy_slots ~slots dst.Body.vertices src.Body.vertices
  ; radius = copy_slots ~slots dst.Body.radius src.Body.radius
  }

let copy_joint ~slots (dst : ('s, 'd) Joint.j) (src : ('s, 'd) Joint.j) =
  { Joint.a_index = copy_slots ~slots dst.Joint.a_index src.Joint.a_index
  ; b_index = copy_slots ~slots dst.Joint.b_index src.Joint.b_index
  ; a_position = copy_slots ~slots dst.Joint.a_position src.Joint.a_position
  ; b_position = copy_slots ~slots dst.Joint.b_position src.Joint.b_position
  ; global_position =
      copy_slots ~slots dst.Joint.global_position src.Joint.global_position
  ; active = copy_slots ~slots dst.Joint.active src.Joint.active
  ; acc_impulse = copy_slots ~slots dst.Joint.acc_impulse src.Joint.acc_impulse
  ; acc_angular_impulse =
      copy_slots ~slots dst.Joint.acc_angular_impulse src.Joint.acc_angular_impulse
  ; motor_speed = copy_slots ~slots dst.Joint.motor_speed src.Joint.motor_speed
  ; motor_power = copy_slots ~slots dst.Joint.motor_power src.Joint.motor_power
  ; motor_on = copy_slots ~slots dst.Joint.motor_on src.Joint.motor_on
  ; limited = copy_slots ~slots dst.Joint.limited src.Joint.limited
  ; min_rotation = copy_slots ~slots dst.Joint.min_rotation src.Joint.min_rotation
  ; max_rotation = copy_slots ~slots dst.Joint.max_rotation src.Joint.max_rotation
  ; is_fixed = copy_slots ~slots dst.Joint.is_fixed src.Joint.is_fixed
  ; rotation = copy_slots ~slots dst.Joint.rotation src.Joint.rotation
  }

let copy_thruster ~slots (dst : ('s, 'd) Thruster.h) (src : ('s, 'd) Thruster.h) =
  { Thruster.object_index =
      copy_slots ~slots dst.Thruster.object_index src.Thruster.object_index
  ; position = copy_slots ~slots dst.Thruster.position src.Thruster.position
  ; rotation = copy_slots ~slots dst.Thruster.rotation src.Thruster.rotation
  ; power = copy_slots ~slots dst.Thruster.power src.Thruster.power
  ; global_position =
      copy_slots ~slots dst.Thruster.global_position src.Thruster.global_position
  ; active = copy_slots ~slots dst.Thruster.active src.Thruster.active
  }

(* The appended polygons sit after the old ones and before the circles, so every
   unified index that named a circle moves up by the polygons added (§1.10). *)
let shift_index ~bound ~by x =
  let index = Int32.to_int x in
  if index >= bound then index + by else index

let shift_indices ~slots ~bound ~by src =
  let rec loop k acc =
    if k >= slots
    then acc
    else (
      let index = shift_index ~bound ~by (Nx.item [ k ] src) in
      loop (k + 1) (Nx.set [ Nx.I k ] (Nx.scalar Nx.int32 (Int32.of_int index)) acc))
  in
  loop 0 src

let expand l spec =
  let old = l.Level.spec in
  let state = l.Level.state in
  let require ~container ~have ~want =
    if want < have
    then
      fail "kinetix: Level_io.expand: %s would shrink from %d to %d" container have want
  in
  require
    ~container:"num_polygons"
    ~have:old.Spec.num_polygons
    ~want:spec.Spec.num_polygons;
  require ~container:"num_circles" ~have:old.Spec.num_circles ~want:spec.Spec.num_circles;
  require ~container:"num_joints" ~have:old.Spec.num_joints ~want:spec.Spec.num_joints;
  require
    ~container:"num_thrusters"
    ~have:old.Spec.num_thrusters
    ~want:spec.Spec.num_thrusters;
  let dtype = Nx.dtype state.State.gravity in
  let fresh = State.create dtype spec in
  let added_polygons = spec.Spec.num_polygons - old.Spec.num_polygons in
  (* A unified index past the old polygons named a circle, and the polygons
     appended before the circles move it up by the polygons added (§1.10). *)
  let shift ~slots indices =
    if added_polygons = 0
    then indices
    else shift_indices ~slots ~bound:old.Spec.num_polygons ~by:added_polygons indices
  in
  let old_role = state.State.role in
  let new_role = fresh.State.role in
  let role =
    { State.Role.polygon =
        copy_slots
          ~slots:old.Spec.num_polygons
          new_role.State.Role.polygon
          old_role.State.Role.polygon
    ; circle =
        copy_slots
          ~slots:old.Spec.num_circles
          new_role.State.Role.circle
          old_role.State.Role.circle
    ; polygon_highlighted =
        copy_slots
          ~slots:old.Spec.num_polygons
          new_role.State.Role.polygon_highlighted
          old_role.State.Role.polygon_highlighted
    ; circle_highlighted =
        copy_slots
          ~slots:old.Spec.num_circles
          new_role.State.Role.circle_highlighted
          old_role.State.Role.circle_highlighted
    }
  in
  let old_density = state.State.density in
  let new_density = fresh.State.density in
  let density =
    { State.Density.polygon =
        copy_slots
          ~slots:old.Spec.num_polygons
          new_density.State.Density.polygon
          old_density.State.Density.polygon
    ; circle =
        copy_slots
          ~slots:old.Spec.num_circles
          new_density.State.Density.circle
          old_density.State.Density.circle
    }
  in
  let old_binding = state.State.binding in
  let new_binding = fresh.State.binding in
  let binding =
    { State.Binding.motor =
        copy_slots
          ~slots:old.Spec.num_joints
          new_binding.State.Binding.motor
          old_binding.State.Binding.motor
    ; thruster =
        copy_slots
          ~slots:old.Spec.num_thrusters
          new_binding.State.Binding.thruster
          old_binding.State.Binding.thruster
    ; motor_auto =
        copy_slots
          ~slots:old.Spec.num_joints
          new_binding.State.Binding.motor_auto
          old_binding.State.Binding.motor_auto
    }
  in
  let copied_joint =
    copy_joint ~slots:old.Spec.num_joints fresh.State.joint state.State.joint
  in
  let joint =
    { copied_joint with
      Joint.a_index = shift ~slots:old.Spec.num_joints copied_joint.Joint.a_index
    ; b_index = shift ~slots:old.Spec.num_joints copied_joint.Joint.b_index
    }
  in
  let copied_thruster =
    copy_thruster ~slots:old.Spec.num_thrusters fresh.State.thruster state.State.thruster
  in
  let thruster =
    { copied_thruster with
      Thruster.object_index =
        shift ~slots:old.Spec.num_thrusters copied_thruster.Thruster.object_index
    }
  in
  (* The contacts of the smaller world name shapes at the old indices, so they
     are dropped rather than carried over; the matrix is rederived from the
     joints, as it is everywhere else. The timestep and the last distance
     belong to the episode, not to the capacity, so they survive. *)
  let state =
    { state with
      State.polygon =
        copy_body ~slots:old.Spec.num_polygons fresh.State.polygon state.State.polygon
    ; circle = copy_body ~slots:old.Spec.num_circles fresh.State.circle state.State.circle
    ; joint
    ; thruster
    ; contact = fresh.State.contact
    ; collision_matrix = fresh.State.collision_matrix
    ; role
    ; density
    ; binding
    }
  in
  let state = { state with State.collision_matrix = State.collision_matrix state } in
  { Level.spec; params = l.Level.params; state }

(* {1:data_dir} *)

let is_dir path =
  Sys.file_exists path
  &&
  try Sys.is_directory path with
  | Sys_error _ -> false

(* A checkout keeps the corpus at [packages/kinetix/data/levels]; a dune test
   build copies it next to the test. Walking up from the executable and from the
   working directory covers both, so nothing is resolved at build time. *)
let search_depth = 8

let find_levels start =
  let rec up dir depth =
    let candidate = Filename.concat dir "data/levels" in
    if is_dir candidate
    then Some candidate
    else if depth = 0
    then None
    else up (Filename.dirname dir) (depth - 1)
  in
  up start search_depth

let data_dir =
  match find_levels (Filename.dirname Sys.executable_name) with
  | Some dir -> dir
  | None ->
    (match find_levels (Sys.getcwd ()) with
     | Some dir -> dir
     | None -> "data/levels")
