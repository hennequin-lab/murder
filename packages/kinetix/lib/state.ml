(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Role = struct
  type ('a, 'd) t =
    { polygon : 'd Nx.int32_t
    ; circle : 'd Nx.int32_t
    ; polygon_highlighted : 'a
    ; circle_highlighted : 'a
    }
  [@@deriving ptree]

  type ('s, 'd) r = ((float, 's, 'd) Nx.t, 'd) t
  type ('a, 'd) desc = ('a, 'd) t

  module Desc = struct
    type ('a, 'd) t = ('a, 'd) desc

    let walk = walk
  end

  let create dt spec =
    let p = spec.Spec.num_polygons
    and c = spec.Spec.num_circles in
    { polygon = Nx.zeros Nx.int32 [| p |]
    ; circle = Nx.zeros Nx.int32 [| c |]
    ; polygon_highlighted = Nx.zeros dt [| p |]
    ; circle_highlighted = Nx.zeros dt [| c |]
    }

  let cast dt (t : ('s, 'd) r) =
    { polygon = t.polygon
    ; circle = t.circle
    ; polygon_highlighted = Nx.cast dt t.polygon_highlighted
    ; circle_highlighted = Nx.cast dt t.circle_highlighted
    }

  let place : type sd dev e. e Nx.Placement.t -> (sd, dev) r -> (sd, e) r =
    fun p x -> Nx.Ptree.place (module Desc) p x
end

module Density = struct
  type ('a, 'd) t =
    { polygon : 'a
    ; circle : 'a
    }
  [@@deriving ptree]

  type ('s, 'd) d = ((float, 's, 'd) Nx.t, 'd) t
  type ('a, 'd) desc = ('a, 'd) t

  module Desc = struct
    type ('a, 'd) t = ('a, 'd) desc

    let walk = walk
  end

  let create dt spec =
    { polygon = Nx.ones dt [| spec.Spec.num_polygons |]
    ; circle = Nx.ones dt [| spec.Spec.num_circles |]
    }

  let cast dt (t : ('s, 'd) d) =
    { polygon = Nx.cast dt t.polygon; circle = Nx.cast dt t.circle }

  let place : type sd dev e. e Nx.Placement.t -> (sd, dev) d -> (sd, e) d =
    fun p x -> Nx.Ptree.place (module Desc) p x
end

module Binding = struct
  type ('a, 'd) t =
    { motor : 'd Nx.int32_t
    ; thruster : 'd Nx.int32_t
    ; motor_auto : 'a
    }
  [@@deriving ptree]

  type ('s, 'd) b = ((float, 's, 'd) Nx.t, 'd) t
  type ('a, 'd) desc = ('a, 'd) t

  module Desc = struct
    type ('a, 'd) t = ('a, 'd) desc

    let walk = walk
  end

  let create dt spec =
    { motor = Nx.zeros Nx.int32 [| spec.Spec.num_joints |]
    ; thruster = Nx.zeros Nx.int32 [| spec.Spec.num_thrusters |]
    ; motor_auto = Nx.zeros dt [| spec.Spec.num_joints |]
    }

  let cast dt (t : ('s, 'd) b) =
    { motor = t.motor; thruster = t.thruster; motor_auto = Nx.cast dt t.motor_auto }

  let place : type sd dev e. e Nx.Placement.t -> (sd, dev) b -> (sd, e) b =
    fun p x -> Nx.Ptree.place (module Desc) p x
end

type ('a, 'd) t =
  { polygon : ('a, 'd) Body.t
  ; circle : ('a, 'd) Body.t
  ; joint : ('a, 'd) Joint.t
  ; thruster : ('a, 'd) Thruster.t
  ; contact : ('a, 'd) Contact.t
  ; collision_matrix : 'a
  ; gravity : 'a
  ; role : ('a, 'd) Role.t
  ; density : ('a, 'd) Density.t
  ; binding : ('a, 'd) Binding.t
  ; timestep : 'd Nx.int32_t
  ; last_distance : 'a
  }
[@@deriving ptree]

type ('s, 'd) s = ((float, 's, 'd) Nx.t, 'd) t
type 'd f32 = (Nx.float32_elt, 'd) s
type ('a, 'd) desc = ('a, 'd) t

module Desc = struct
  type ('a, 'd) t = ('a, 'd) desc

  let walk = walk
end

let ptree () = Nx.Ptree.instantiate (module Desc)

let create dt spec =
  let n = Spec.num_shapes spec in
  let identity = Nx.eye dt n in
  { polygon =
      Body.create dt ~num:spec.Spec.num_polygons ~max_vertices:spec.Spec.max_vertices
  ; circle =
      Body.create dt ~num:spec.Spec.num_circles ~max_vertices:spec.Spec.max_vertices
  ; joint = Joint.create dt ~num:spec.Spec.num_joints
  ; thruster = Thruster.create dt ~num:spec.Spec.num_thrusters
  ; contact = Contact.create dt spec
  ; collision_matrix = Nx.sub (Nx.full dt [| n; n |] 1.) identity
  ; gravity = Nx.create dt [| 2 |] [| 0.; -9.81 |]
  ; role = Role.create dt spec
  ; density = Density.create dt spec
  ; binding = Binding.create dt spec
  ; timestep = Nx.zeros Nx.int32 [||]
  ; last_distance = Nx.scalar dt (-1.)
  }

let cast dt (t : ('s, 'd) s) =
  { polygon = Body.cast dt t.polygon
  ; circle = Body.cast dt t.circle
  ; joint = Joint.cast dt t.joint
  ; thruster = Thruster.cast dt t.thruster
  ; contact = Contact.cast dt t.contact
  ; collision_matrix = Nx.cast dt t.collision_matrix
  ; gravity = Nx.cast dt t.gravity
  ; role = Role.cast dt t.role
  ; density = Density.cast dt t.density
  ; binding = Binding.cast dt t.binding
  ; timestep = t.timestep
  ; last_distance = Nx.cast dt t.last_distance
  }

let place : type sd dev e. e Nx.Placement.t -> (sd, dev) s -> (sd, e) s =
  fun p x -> Nx.Ptree.place (module Desc) p x

(* The two halves, cleared. Both keep every array's shape and dtype, so the
   int32 index and counter arrays stay int32. No spec is in scope, so a cleared
   array is an [*_like] of the one it replaces. *)

let zero_body (b : ('s, 'd) Body.b) : ('s, 'd) Body.b =
  { position = Nx.zeros_like b.position
  ; rotation = Nx.zeros_like b.rotation
  ; velocity = Nx.zeros_like b.velocity
  ; angular_velocity = Nx.zeros_like b.angular_velocity
  ; inverse_mass = Nx.zeros_like b.inverse_mass
  ; inverse_inertia = Nx.zeros_like b.inverse_inertia
  ; friction = Nx.zeros_like b.friction
  ; restitution = Nx.zeros_like b.restitution
  ; collision_mode = Nx.zeros_like b.collision_mode
  ; active = Nx.zeros_like b.active
  ; n_vertices = Nx.zeros_like b.n_vertices
  ; vertices = Nx.zeros_like b.vertices
  ; radius = Nx.zeros_like b.radius
  }

let zero_joint (j : ('s, 'd) Joint.j) : ('s, 'd) Joint.j =
  { a_index = Nx.zeros_like j.a_index
  ; b_index = Nx.zeros_like j.b_index
  ; a_position = Nx.zeros_like j.a_position
  ; b_position = Nx.zeros_like j.b_position
  ; global_position = Nx.zeros_like j.global_position
  ; active = Nx.zeros_like j.active
  ; acc_impulse = Nx.zeros_like j.acc_impulse
  ; acc_angular_impulse = Nx.zeros_like j.acc_angular_impulse
  ; motor_speed = Nx.zeros_like j.motor_speed
  ; motor_power = Nx.zeros_like j.motor_power
  ; motor_on = Nx.zeros_like j.motor_on
  ; limited = Nx.zeros_like j.limited
  ; min_rotation = Nx.zeros_like j.min_rotation
  ; max_rotation = Nx.zeros_like j.max_rotation
  ; is_fixed = Nx.zeros_like j.is_fixed
  ; rotation = Nx.zeros_like j.rotation
  }

let zero_thruster (h : ('s, 'd) Thruster.h) : ('s, 'd) Thruster.h =
  { object_index = Nx.zeros_like h.object_index
  ; position = Nx.zeros_like h.position
  ; rotation = Nx.zeros_like h.rotation
  ; power = Nx.zeros_like h.power
  ; global_position = Nx.zeros_like h.global_position
  ; active = Nx.zeros_like h.active
  }

let zero_manifold (m : ('s, 'd) Contact.Manifold.m) : ('s, 'd) Contact.Manifold.m =
  { normal = Nx.zeros_like m.normal
  ; penetration = Nx.zeros_like m.penetration
  ; point = Nx.zeros_like m.point
  ; active = Nx.zeros_like m.active
  ; acc_normal = Nx.zeros_like m.acc_normal
  ; acc_tangent = Nx.zeros_like m.acc_tangent
  ; restitution_target = Nx.zeros_like m.restitution_target
  }

let zero_contact (c : ('s, 'd) Contact.c) : ('s, 'd) Contact.c =
  { polygon_polygon = zero_manifold c.polygon_polygon
  ; circle_polygon = zero_manifold c.circle_polygon
  ; circle_circle = zero_manifold c.circle_circle
  }

let simulation (t : ('s, 'd) s) =
  { t with
    role =
      { polygon = Nx.zeros_like t.role.polygon
      ; circle = Nx.zeros_like t.role.circle
      ; polygon_highlighted = Nx.zeros_like t.role.polygon_highlighted
      ; circle_highlighted = Nx.zeros_like t.role.circle_highlighted
      }
  ; density =
      { polygon = Nx.ones_like t.density.polygon; circle = Nx.ones_like t.density.circle }
  ; binding =
      { motor = Nx.zeros_like t.binding.motor
      ; thruster = Nx.zeros_like t.binding.thruster
      ; motor_auto = Nx.zeros_like t.binding.motor_auto
      }
  ; timestep = Nx.zeros_like t.timestep
  ; last_distance = Nx.full_like t.last_distance (-1.)
  }

let task_of (t : ('s, 'd) s) =
  { t with
    polygon = zero_body t.polygon
  ; circle = zero_body t.circle
  ; joint = zero_joint t.joint
  ; thruster = zero_thruster t.thruster
  ; contact = zero_contact t.contact
  ; collision_matrix = Nx.zeros_like t.collision_matrix
  ; gravity = Nx.zeros_like t.gravity
  }

let num_shapes = Spec.num_shapes

(* The slot axis is the leading one; a batch is an axis in front of it that
   {!Rune.vmap} strips from the lane, so a leading axis is the slot axis in a
   compiled program too. *)
let num_polygons (t : ('s, 'd) s) = Body.num_slots t.polygon
let num_circles (t : ('s, 'd) s) = Body.num_slots t.circle

(* A global shape index is a polygon slot below [num_polygons] and a circle
   slot above it, so concatenating the two containers turns the branch into
   one gather, and an out-of-range index reads zero rather than raising. *)
let select_position (t : ('s, 'd) s) index =
  Nx.take
    ~axis:0
    (Nx.cast Nx.int64 index)
    (Nx.concatenate ~axis:0 [ t.polygon.position; t.circle.position ])

let select_pose (t : ('s, 'd) s) index =
  ( select_position t index
  , Nx.take
      ~axis:0
      (Nx.cast Nx.int64 index)
      (Nx.concatenate ~axis:0 [ t.polygon.rotation; t.circle.rotation ]) )

let refresh_caches (t : ('s, 'd) s) =
  let joint =
    let position, rotation = select_pose t t.joint.a_index in
    { t.joint with
      global_position = Nx.add position (Vec2.rot rotation t.joint.a_position)
    }
  in
  let thruster =
    let position, rotation = select_pose t t.thruster.object_index in
    { t.thruster with
      global_position = Nx.add position (Vec2.rot rotation t.thruster.position)
    }
  in
  { t with joint; thruster }

(* Jax2D's joint filtering (doc/notes/01-jax2d-physics.md §2.3): the joint
   slots are scanned in order and the scan runs [J] times over them, so a pair
   of joints narrows the matrix by repeated application. A slot narrows the rows
   and columns of every jointed pair. The four writes go through one functional
   update, so a later write wins where two overlap: [m.(a).(a)] ends as
   [cand.(a)], not 1, which is why a jointed pair excludes itself. The values are
   0 or 1 floats, so a product is a conjunction. *)
let collision_matrix (t : ('s, 'd) s) =
  let n = num_polygons t + num_circles t in
  let joint_slots = Joint.num_slots t.joint in
  let initial =
    Nx.sub
      (Nx.ones_like t.collision_matrix)
      (Nx.eye_at (Nx.placement t.collision_matrix) (Nx.dtype t.collision_matrix) n)
  in
  let matrix = ref initial in
  for _pass = 1 to joint_slots do
    for slot = 0 to joint_slots - 1 do
      let read x = Nx.slice [ Nx.I slot ] x in
      let a = Nx.cast Nx.int64 (read t.joint.a_index)
      and b = Nx.cast Nx.int64 (read t.joint.b_index) in
      let active = read t.joint.active in
      let m = !matrix in
      let row = Nx.mul (Nx.take ~axis:0 a m) (Nx.take ~axis:0 b m) in
      let col = Nx.mul (Nx.take ~axis:1 b m) (Nx.take ~axis:1 a m) in
      let cand = Nx.mul row col in
      let written = Nx.set [ Nx.A; Nx.T b ] cand (Nx.set [ Nx.T a; Nx.A ] cand m) in
      let written = Nx.set [ Nx.A; Nx.T a ] cand (Nx.set [ Nx.T b; Nx.A ] cand written) in
      matrix := Nx.where (Nx.greater_s active 0.) written m
    done
  done;
  !matrix

let recompute_mass (t : ('s, 'd) s) =
  let dt = Nx.dtype t.polygon.position in
  let polygon =
    Body.recompute_mass
      t.polygon
      ~density:t.density.polygon
      ~n_vertices:(Nx.cast dt t.polygon.n_vertices)
  in
  let circle =
    Body.recompute_mass
      t.circle
      ~density:t.density.circle
      ~n_vertices:(Nx.zeros_like t.circle.radius)
  in
  { t with polygon; circle }

(* The parameters are tensors, so a clamp is a broadcast against them rather
   than a host bound: the numbers are Jax2D's [clip_state], and no [Nx.item]
   keeps it out of a compiled step. *)
let clip (t : ('s, 'd) s) (physics : ('s, 'd) Params.physics) =
  let clamp bound x = Nx.minimum bound (Nx.maximum (Nx.neg bound) x) in
  let clip_body (b : ('s, 'd) Body.b) =
    { b with
      position = clamp physics.Params.Physics.clip_position b.position
    ; velocity = clamp physics.clip_velocity b.velocity
    ; angular_velocity = clamp physics.clip_angular_velocity b.angular_velocity
    }
  in
  { t with polygon = clip_body t.polygon; circle = clip_body t.circle }

(* Kinetix's [permute_state] (doc/notes/04-levels-eval.md §1.12). The fixture
   prefix keeps its slots, because the pair table leaves the fixture polygons out
   of the polygon-polygon list: moving them would move the floor out of the
   fixture. Every other shape is renumbered. [inv] is [argsort] of the new
   order, so [inv.(i)] is where old shape [i] went: an index a level records
   reads through [inv], and the arrays read through the permutation itself. *)
let permute spec key (t : ('s, 'd) s) =
  let p = spec.Spec.num_polygons
  and c = spec.Spec.num_circles
  and sf = spec.Spec.num_static_fixated in
  let keys = Nx.Rng.split ~n:4 key in
  let draw i n =
    let key = keys.(i) in
    Nx.Rng.permutation_at (Nx.Rng.placement key) ~key n
  in
  let perm_c = draw 0 c in
  let rest = draw 1 (p - sf) in
  let perm_j = draw 2 spec.Spec.num_joints in
  let perm_t = draw 3 spec.Spec.num_thrusters in
  let fixtures = Nx.arange_at (Nx.placement rest) Nx.int64 0 sf 1 in
  let perm_p = Nx.concatenate ~axis:0 [ fixtures; Nx.add_s rest (Int64.of_int sf) ] in
  let inv =
    Nx.argsort (Nx.concatenate ~axis:0 [ perm_p; Nx.add_s perm_c (Int64.of_int p) ])
  in
  let relabel (index : 'd Nx.int32_t) =
    Nx.cast Nx.int32 (Nx.take ~axis:0 (Nx.cast Nx.int64 index) inv)
  in
  let polygon =
    { Body.position = Nx.take ~axis:0 perm_p t.polygon.position
    ; rotation = Nx.take ~axis:0 perm_p t.polygon.rotation
    ; velocity = Nx.take ~axis:0 perm_p t.polygon.velocity
    ; angular_velocity = Nx.take ~axis:0 perm_p t.polygon.angular_velocity
    ; inverse_mass = Nx.take ~axis:0 perm_p t.polygon.inverse_mass
    ; inverse_inertia = Nx.take ~axis:0 perm_p t.polygon.inverse_inertia
    ; friction = Nx.take ~axis:0 perm_p t.polygon.friction
    ; restitution = Nx.take ~axis:0 perm_p t.polygon.restitution
    ; collision_mode = Nx.take ~axis:0 perm_p t.polygon.collision_mode
    ; active = Nx.take ~axis:0 perm_p t.polygon.active
    ; n_vertices = Nx.take ~axis:0 perm_p t.polygon.n_vertices
    ; vertices = Nx.take ~axis:0 perm_p t.polygon.vertices
    ; radius = Nx.take ~axis:0 perm_p t.polygon.radius
    }
  in
  let circle =
    { Body.position = Nx.take ~axis:0 perm_c t.circle.position
    ; rotation = Nx.take ~axis:0 perm_c t.circle.rotation
    ; velocity = Nx.take ~axis:0 perm_c t.circle.velocity
    ; angular_velocity = Nx.take ~axis:0 perm_c t.circle.angular_velocity
    ; inverse_mass = Nx.take ~axis:0 perm_c t.circle.inverse_mass
    ; inverse_inertia = Nx.take ~axis:0 perm_c t.circle.inverse_inertia
    ; friction = Nx.take ~axis:0 perm_c t.circle.friction
    ; restitution = Nx.take ~axis:0 perm_c t.circle.restitution
    ; collision_mode = Nx.take ~axis:0 perm_c t.circle.collision_mode
    ; active = Nx.take ~axis:0 perm_c t.circle.active
    ; n_vertices = Nx.take ~axis:0 perm_c t.circle.n_vertices
    ; vertices = Nx.take ~axis:0 perm_c t.circle.vertices
    ; radius = Nx.take ~axis:0 perm_c t.circle.radius
    }
  in
  let joint =
    { Joint.a_index = Nx.take ~axis:0 perm_j (relabel t.joint.a_index)
    ; b_index = Nx.take ~axis:0 perm_j (relabel t.joint.b_index)
    ; a_position = Nx.take ~axis:0 perm_j t.joint.a_position
    ; b_position = Nx.take ~axis:0 perm_j t.joint.b_position
    ; global_position = Nx.take ~axis:0 perm_j t.joint.global_position
    ; active = Nx.take ~axis:0 perm_j t.joint.active
    ; acc_impulse = Nx.take ~axis:0 perm_j t.joint.acc_impulse
    ; acc_angular_impulse = Nx.take ~axis:0 perm_j t.joint.acc_angular_impulse
    ; motor_speed = Nx.take ~axis:0 perm_j t.joint.motor_speed
    ; motor_power = Nx.take ~axis:0 perm_j t.joint.motor_power
    ; motor_on = Nx.take ~axis:0 perm_j t.joint.motor_on
    ; limited = Nx.take ~axis:0 perm_j t.joint.limited
    ; min_rotation = Nx.take ~axis:0 perm_j t.joint.min_rotation
    ; max_rotation = Nx.take ~axis:0 perm_j t.joint.max_rotation
    ; is_fixed = Nx.take ~axis:0 perm_j t.joint.is_fixed
    ; rotation = Nx.take ~axis:0 perm_j t.joint.rotation
    }
  in
  let thruster =
    { Thruster.object_index = Nx.take ~axis:0 perm_t (relabel t.thruster.object_index)
    ; position = Nx.take ~axis:0 perm_t t.thruster.position
    ; rotation = Nx.take ~axis:0 perm_t t.thruster.rotation
    ; power = Nx.take ~axis:0 perm_t t.thruster.power
    ; global_position = Nx.take ~axis:0 perm_t t.thruster.global_position
    ; active = Nx.take ~axis:0 perm_t t.thruster.active
    }
  in
  let role =
    { Role.polygon = Nx.take ~axis:0 perm_p t.role.polygon
    ; circle = Nx.take ~axis:0 perm_c t.role.circle
    ; polygon_highlighted = Nx.take ~axis:0 perm_p t.role.polygon_highlighted
    ; circle_highlighted = Nx.take ~axis:0 perm_c t.role.circle_highlighted
    }
  in
  let density =
    { Density.polygon = Nx.take ~axis:0 perm_p t.density.polygon
    ; circle = Nx.take ~axis:0 perm_c t.density.circle
    }
  in
  let binding =
    { Binding.motor = Nx.take ~axis:0 perm_j t.binding.motor
    ; thruster = Nx.take ~axis:0 perm_t t.binding.thruster
    ; motor_auto = Nx.take ~axis:0 perm_j t.binding.motor_auto
    }
  in
  let permuted = { t with polygon; circle; joint; thruster; role; density; binding } in
  { permuted with collision_matrix = collision_matrix permuted }

(* Joints and thrusters have no [num_active] of their own: their flag arrays are
   floats, so [Nx.cast] and a count on the host is what is left. *)
let count_flags (x : (float, 's, Nx.host) Nx.t) =
  Array.fold_left
    (fun n (v : int32) -> if v <> 0l then n + 1 else n)
    0
    (Nx.to_array (Nx.cast Nx.int32 x))

(* [last_distance] is printed as a number rather than as a distance: the goal
   distance is {!Reward}'s, and {!Reward} reads this module. *)
let pp ppf (t : ('s, Nx.host) s) =
  Format.fprintf
    ppf
    "t=%ld polygons=%d circles=%d joints=%d thrusters=%d contacts=%d last_distance=%g"
    (Nx.item [] t.timestep)
    (Body.num_active t.polygon)
    (Body.num_active t.circle)
    (count_flags t.joint.active)
    (count_flags t.thruster.active)
    (Contact.num_active t.contact)
    (Nx.item [] t.last_distance)

let shape_string (s : int array) =
  Printf.sprintf "[|%s|]" (String.concat ";" (Array.to_list (Array.map string_of_int s)))

let validate (t : ('s, Nx.host) s) spec =
  let fail fmt =
    Format.kasprintf (fun m -> Error ("kinetix: State.validate: " ^ m)) fmt
  in
  let p = spec.Spec.num_polygons
  and c = spec.Spec.num_circles
  and j = spec.Spec.num_joints
  and h = spec.Spec.num_thrusters
  and v = spec.Spec.max_vertices
  and mb = spec.Spec.num_motor_bindings
  and tb = spec.Spec.num_thruster_bindings in
  let n = p + c in
  let rr, cr, cc = Spec.num_manifolds spec in
  (* One problem per call: the checks are run in the order the record is laid
     out, so a caller fixing a file sees it in the order it was written. *)
  let first checks =
    List.fold_left
      (fun acc check ->
         match acc with
         | Ok () -> check ()
         | Error _ as e -> e)
      (Ok ())
      checks
  in
  let shape name (x : (_, _, _) Nx.t) want =
    let got = Nx.shape x in
    if Array.equal Int.equal got want
    then Ok ()
    else fail "%s has shape %s, expected %s" name (shape_string got) (shape_string want)
  in
  let body_shapes name (b : ('s, Nx.host) Body.b) num =
    [ shape (name ^ ".position") b.position [| num; 2 |]
    ; shape (name ^ ".rotation") b.rotation [| num |]
    ; shape (name ^ ".velocity") b.velocity [| num; 2 |]
    ; shape (name ^ ".angular_velocity") b.angular_velocity [| num |]
    ; shape (name ^ ".inverse_mass") b.inverse_mass [| num |]
    ; shape (name ^ ".inverse_inertia") b.inverse_inertia [| num |]
    ; shape (name ^ ".friction") b.friction [| num |]
    ; shape (name ^ ".restitution") b.restitution [| num |]
    ; shape (name ^ ".collision_mode") b.collision_mode [| num |]
    ; shape (name ^ ".active") b.active [| num |]
    ; shape (name ^ ".n_vertices") b.n_vertices [| num |]
    ; shape (name ^ ".vertices") b.vertices [| num; v; 2 |]
    ; shape (name ^ ".radius") b.radius [| num |]
    ]
  in
  let joint_shapes (x : ('s, Nx.host) Joint.j) =
    [ shape "joint.a_index" x.a_index [| j |]
    ; shape "joint.b_index" x.b_index [| j |]
    ; shape "joint.a_position" x.a_position [| j; 2 |]
    ; shape "joint.b_position" x.b_position [| j; 2 |]
    ; shape "joint.global_position" x.global_position [| j; 2 |]
    ; shape "joint.active" x.active [| j |]
    ; shape "joint.acc_impulse" x.acc_impulse [| j; 2 |]
    ; shape "joint.acc_angular_impulse" x.acc_angular_impulse [| j |]
    ; shape "joint.motor_speed" x.motor_speed [| j |]
    ; shape "joint.motor_power" x.motor_power [| j |]
    ; shape "joint.motor_on" x.motor_on [| j |]
    ; shape "joint.limited" x.limited [| j |]
    ; shape "joint.min_rotation" x.min_rotation [| j |]
    ; shape "joint.max_rotation" x.max_rotation [| j |]
    ; shape "joint.is_fixed" x.is_fixed [| j |]
    ; shape "joint.rotation" x.rotation [| j |]
    ]
  in
  let thruster_shapes (x : ('s, Nx.host) Thruster.h) =
    [ shape "thruster.object_index" x.object_index [| h |]
    ; shape "thruster.position" x.position [| h; 2 |]
    ; shape "thruster.rotation" x.rotation [| h |]
    ; shape "thruster.power" x.power [| h |]
    ; shape "thruster.global_position" x.global_position [| h; 2 |]
    ; shape "thruster.active" x.active [| h |]
    ]
  in
  let manifold_shapes name (m : ('s, Nx.host) Contact.Manifold.m) num slots =
    [ shape (name ^ ".normal") m.normal [| num; slots; 2 |]
    ; shape (name ^ ".penetration") m.penetration [| num; slots |]
    ; shape (name ^ ".point") m.point [| num; slots; 2 |]
    ; shape (name ^ ".active") m.active [| num; slots |]
    ; shape (name ^ ".acc_normal") m.acc_normal [| num; slots |]
    ; shape (name ^ ".acc_tangent") m.acc_tangent [| num; slots |]
    ; shape (name ^ ".restitution_target") m.restitution_target [| num; slots |]
    ]
  in
  let shapes =
    body_shapes "polygon" t.polygon p
    @ body_shapes "circle" t.circle c
    @ joint_shapes t.joint
    @ thruster_shapes t.thruster
    @ manifold_shapes "contact.polygon_polygon" t.contact.polygon_polygon rr 2
    @ manifold_shapes "contact.circle_polygon" t.contact.circle_polygon cr 1
    @ manifold_shapes "contact.circle_circle" t.contact.circle_circle cc 1
    @ [ shape "collision_matrix" t.collision_matrix [| n; n |]
      ; shape "gravity" t.gravity [| 2 |]
      ; shape "role.polygon" t.role.polygon [| p |]
      ; shape "role.circle" t.role.circle [| c |]
      ; shape "role.polygon_highlighted" t.role.polygon_highlighted [| p |]
      ; shape "role.circle_highlighted" t.role.circle_highlighted [| c |]
      ; shape "density.polygon" t.density.polygon [| p |]
      ; shape "density.circle" t.density.circle [| c |]
      ; shape "binding.motor" t.binding.motor [| j |]
      ; shape "binding.thruster" t.binding.thruster [| h |]
      ; shape "binding.motor_auto" t.binding.motor_auto [| j |]
      ; shape "timestep" t.timestep [||]
      ; shape "last_distance" t.last_distance [||]
      ]
  in
  let flags (x : (float, 's, Nx.host) Nx.t) = Nx.to_array (Nx.cast Nx.int32 x) in
  let ints (x : Nx.host Nx.int32_t) = Nx.to_array x in
  let joint_indices () =
    let active = flags t.joint.active
    and a = ints t.joint.a_index
    and b = ints t.joint.b_index in
    let rec go i =
      if i >= Array.length active
      then Ok ()
      else if active.(i) = 0l
      then go (i + 1)
      else if a.(i) < 0l || Int32.to_int a.(i) >= n
      then
        fail "joint.a_index[%d] is %ld: an active joint names a shape in [0;%d)" i a.(i) n
      else if b.(i) < 0l || Int32.to_int b.(i) >= n
      then
        fail "joint.b_index[%d] is %ld: an active joint names a shape in [0;%d)" i b.(i) n
      else go (i + 1)
    in
    go 0
  in
  let thruster_indices () =
    let active = flags t.thruster.active
    and object_index = ints t.thruster.object_index in
    let rec go i =
      if i >= Array.length active
      then Ok ()
      else if
        active.(i) <> 0l && (object_index.(i) < 0l || Int32.to_int object_index.(i) >= n)
      then
        fail
          "thruster.object_index[%d] is %ld: an active thruster names a shape in [0;%d)"
          i
          object_index.(i)
          n
      else go (i + 1)
    in
    go 0
  in
  let bindings () =
    let check entity name (x : int32 array) (active : int32 array) limit =
      let rec go i =
        if i >= Array.length x
        then Ok ()
        else if active.(i) <> 0l && (x.(i) < 0l || Int32.to_int x.(i) >= limit)
        then
          fail
            "%s[%d] is %ld: an active %s reads a channel in [0;%d)"
            name
            i
            x.(i)
            entity
            limit
        else go (i + 1)
      in
      go 0
    in
    first
      [ (fun () ->
          check "joint" "binding.motor" (ints t.binding.motor) (flags t.joint.active) mb)
      ; (fun () ->
          check
            "thruster"
            "binding.thruster"
            (ints t.binding.thruster)
            (flags t.thruster.active)
            tb)
      ]
  in
  let circle_radius () =
    let active = flags t.circle.active in
    let radius = Nx.to_array t.circle.radius in
    let rec go i =
      if i >= Array.length radius
      then Ok ()
      else if active.(i) <> 0l && not (radius.(i) > 0.)
      then
        fail
          "circle.radius[%d] is %g: an active circle has a positive radius"
          i
          radius.(i)
      else go (i + 1)
    in
    go 0
  in
  let polygon_vertices () =
    let active = flags t.polygon.active in
    let counts = ints t.polygon.n_vertices in
    let rec go i =
      if i >= Array.length counts
      then Ok ()
      else (
        let count = Int32.to_int counts.(i) in
        if active.(i) <> 0l && (count < 3 || count > v)
        then fail "polygon.n_vertices[%d] is %d: an active polygon has 3 to %d" i count v
        else go (i + 1))
    in
    go 0
  in
  let finite name (x : (float, 's, Nx.host) Nx.t) active =
    let a = Nx.to_array x in
    if Array.length a = 0
    then Ok ()
    else (
      let per = Array.length a / (Nx.shape x).(0) in
      let rec go k =
        if k >= Array.length a
        then Ok ()
        else if active.(k / per) = 0l || Float.is_finite a.(k)
        then go (k + 1)
        else fail "%s[%d] is %g, which is not finite" name (k / per) a.(k)
      in
      go 0)
  in
  let body_finite name (b : ('s, Nx.host) Body.b) =
    let active = flags b.active in
    first
      [ (fun () -> finite (name ^ ".position") b.position active)
      ; (fun () -> finite (name ^ ".rotation") b.rotation active)
      ; (fun () -> finite (name ^ ".velocity") b.velocity active)
      ; (fun () -> finite (name ^ ".angular_velocity") b.angular_velocity active)
      ; (fun () -> finite (name ^ ".inverse_mass") b.inverse_mass active)
      ; (fun () -> finite (name ^ ".inverse_inertia") b.inverse_inertia active)
      ; (fun () -> finite (name ^ ".friction") b.friction active)
      ; (fun () -> finite (name ^ ".restitution") b.restitution active)
      ; (fun () -> finite (name ^ ".active") b.active active)
      ; (fun () -> finite (name ^ ".vertices") b.vertices active)
      ; (fun () -> finite (name ^ ".radius") b.radius active)
      ]
  in
  first
    (List.map (fun r () -> r) shapes
     @ [ joint_indices
       ; thruster_indices
       ; bindings
       ; circle_radius
       ; polygon_vertices
       ; (fun () -> body_finite "polygon" t.polygon)
       ; (fun () -> body_finite "circle" t.circle)
       ])
