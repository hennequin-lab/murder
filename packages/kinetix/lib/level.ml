(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('s, 'd) t =
  { spec : Spec.t
  ; params : ('s, 'd) Params.p
  ; state : ('s, 'd) State.s
  }

type ('s, 'd) lvl = ('s, 'd) t
type 'd f32 = (Nx.float32_elt, 'd) lvl

(* A builder is a host function: it reads the [active] flags to find the first
   free slot and writes that one slot with a host position. Nothing is
   reallocated, so a built level has the capacity it was created at. *)

let flatten_xy vertices =
  let n = Array.length vertices in
  Array.init (2 * n) (fun i ->
    let x, y = vertices.(i / 2) in
    if i land 1 = 0 then x else y)

(* A vertex slot holds [max_vertices] rows whatever the body uses. Rows past
   [n_vertices] are zero, and every geometric routine masks them. *)
let padded_xy ~max_vertices flat =
  let out = Array.make (2 * max_vertices) 0. in
  Array.blit flat 0 out 0 (min (Array.length flat) (2 * max_vertices));
  out

let write_float dt slot v x = Nx.set [ Nx.I slot ] (Nx.scalar dt v) x
let write_int slot v x = Nx.set [ Nx.I slot ] (Nx.scalar Nx.int32 (Int32.of_int v)) x
let write_pair dt slot (u, v) x = Nx.set [ Nx.I slot ] (Nx.create dt [| 2 |] [| u; v |]) x

let write_vertices dt ~max_vertices slot flat x =
  Nx.set [ Nx.I slot ] (Nx.create dt [| max_vertices; 2 |] flat) x

(* One body slot, written in full: a builder writes every field, so a recycled
   slot cannot carry a stale value into the new body. [vertices] is the padded
   [max_vertices × 2] array the container stores. *)
let write_body
      dt
      ~max_vertices
      slot
      body
      ~position
      ~rotation
      ~velocity
      ~angular_velocity
      ~inverse_mass
      ~inverse_inertia
      ~friction
      ~restitution
      ~mode
      ~active
      ~n_vertices
      ~vertices
      ~radius
  =
  { Body.position = write_pair dt slot position body.Body.position
  ; rotation = write_float dt slot rotation body.Body.rotation
  ; velocity = write_pair dt slot velocity body.Body.velocity
  ; angular_velocity = write_float dt slot angular_velocity body.Body.angular_velocity
  ; inverse_mass = write_float dt slot inverse_mass body.Body.inverse_mass
  ; inverse_inertia = write_float dt slot inverse_inertia body.Body.inverse_inertia
  ; friction = write_float dt slot friction body.Body.friction
  ; restitution = write_float dt slot restitution body.Body.restitution
  ; collision_mode = write_int slot mode body.Body.collision_mode
  ; active = write_float dt slot active body.Body.active
  ; n_vertices = write_int slot n_vertices body.Body.n_vertices
  ; vertices = write_vertices dt ~max_vertices slot vertices body.Body.vertices
  ; radius = write_float dt slot radius body.Body.radius
  }

let first_inactive flags =
  let rec loop i =
    if i = Array.length flags
    then None
    else if Float.equal flags.(i) 0.
    then Some i
    else loop (i + 1)
  in
  loop 0

(* Kinetix's own helpers are a no-op when the array is full. Dropping a body
   silently is worse than refusing to build, so a builder raises instead. *)
let free_slot ~fn ~noun flags =
  match first_inactive flags with
  | Some slot -> slot
  | None ->
    invalid_arg
      (Printf.sprintf
         "kinetix: Level.%s: the %d %s slots are all active"
         fn
         (Array.length flags)
         noun)

let dtype l = Nx.dtype l.state.gravity
let num_shapes l = Spec.num_shapes l.spec

let check_shape_index ~fn ~field ~index ~bound =
  if index < 0 || index >= bound
  then
    invalid_arg
      (Printf.sprintf
         "kinetix: Level.%s: %s is %d, outside the level's %d shapes"
         fn
         field
         index
         bound)

(* [pos a + rot (a.rotation) a_position]: the attach point of a joint or a
   nozzle of a thruster, in world coordinates. The index has a leading axis of
   one because [State.select_pose] gathers along the shape axis; the result is
   squeezed back to the [2] a slot stores. *)
let world_attach_point l ~index ~local =
  let dt = dtype l in
  let shape = Nx.create Nx.int32 [| 1 |] [| Int32.of_int index |] in
  let position, rotation = State.select_pose l.state shape in
  let offset = Nx.create dt [| 1; 2 |] [| fst local; snd local |] in
  Nx.get [ 0 ] (Nx.add position (Vec2.rot rotation offset))

(* The reference's [create_empty_sim] writes this scene at [scene_size = 5] and
   [floor_offset = 0.2]: the floor is a slab under the world box, the walls are
   half-spaces either side of it and the ceiling is a slab above it.

   The walls' local vertices are not centred on their centroid, and that is
   deliberate. The reference writes the scene directly rather than through
   [add_polygon_to_scene], and a fixated body's [position] is never read as a
   centre of mass, so do not subtract a centroid here. *)
let floor_offset = 0.2

let fixture scene_size =
  let s = scene_size
  and f = floor_offset
  and half = scene_size /. 2. in
  [ (* slot 0: the floor. *)
    (half, f -. s), [| half, s +. f; half, -.s -. f; -.half, -.s -. f; -.half, s +. f |]
  ; (* slot 1: the left wall, from x = -s to x = 0. *)
    (0., 0.), [| -.s, s; 0., s; 0., 0.; -.s, 0. |]
  ; (* slot 2: the right wall, from x = s to x = 2s. *)
    (0., 0.), [| s, s; 2. *. s, s; 2. *. s, 0.; s, 0. |]
  ; (* slot 3: the ceiling. *)
    ( (half, (2. *. s) +. f)
    , [| s, s +. f; half, -.s -. f; -.half, -.s -. f; -.half, s +. f |] )
  ]

let write_fixture_slot dt spec slot body (position, vertices) =
  let max_vertices = spec.Spec.max_vertices in
  write_body
    dt
    ~max_vertices
    slot
    body
    ~position
    ~rotation:0.
    ~velocity:(0., 0.)
    ~angular_velocity:0.
    ~inverse_mass:0.
    ~inverse_inertia:0.
    ~friction:1.
    ~restitution:0.
    ~mode:2
    ~active:1.
    ~n_vertices:4
    ~vertices:(padded_xy ~max_vertices (flatten_xy vertices))
    ~radius:0.

let create dt spec =
  let state = State.create dt spec in
  (* The arena is the screen's world box, [screen_width / pixels_per_unit]: a
     different screen is a different arena. *)
  (* The world box, [Sample.floor_extent]'s right edge. It is computed here
     rather than read from [Sample] because a sampler builds levels with this
     module's builders and the dependency cannot run both ways. *)
  let width, _ = spec.Spec.screen in
  let scene_size = Float.of_int width /. Float.of_int spec.Spec.pixels_per_unit in
  let polygon =
    List.fold_left
      (fun body (slot, entry) -> write_fixture_slot dt spec slot body entry)
      state.State.polygon
      (List.mapi (fun slot entry -> slot, entry) (fixture scene_size))
  in
  { spec; params = Params.default dt; state = { state with polygon } }

let cast dt l = { l with params = Params.cast dt l.params; state = State.cast dt l.state }

let place : type sd dev e. e Nx.Placement.t -> (sd, dev) lvl -> (sd, e) lvl =
  fun p l -> { l with params = Params.place p l.params; state = State.place p l.state }

let with_params l params = { l with params }

let add_polygon
      l
      ~position:(px, py)
      ~vertices
      ?(rotation = 0.)
      ?(velocity = 0., 0.)
      ?(angular_velocity = 0.)
      ?(density = 1.)
      ?(friction = 1.)
      ?(restitution = 0.)
      ?(mode = 1)
      ?(fixated = false)
      ?(role = 0)
      ()
  =
  let spec = l.spec in
  let dt = dtype l in
  let max_vertices = spec.Spec.max_vertices in
  let n_vertices = Array.length vertices in
  if n_vertices < 3 || n_vertices > max_vertices
  then
    invalid_arg
      (Printf.sprintf
         "kinetix: Level.add_polygon: %d vertices, expected between 3 and %d"
         n_vertices
         max_vertices);
  let slot =
    free_slot ~fn:"add_polygon" ~noun:"polygon" (Nx.to_array l.state.polygon.active)
  in
  let flat = flatten_xy vertices in
  match Body.mass_properties dt ~n_vertices ~vertices:flat with
  | None ->
    invalid_arg
      (Printf.sprintf
         "kinetix: Level.add_polygon: the %d vertices are degenerate: they are not \
          finite or they enclose no area"
         n_vertices)
  | Some (area, cx, cy, inertia) ->
    (* The caller passes the vertices as a file stores them; [mass_properties]
       reports the offset that moves the centroid onto the position. *)
    let position = px +. cx, py +. cy in
    let relative = Array.map (fun (x, y) -> x -. cx, y -. cy) vertices in
    let inverse_mass = if fixated then 0. else 1. /. (area *. density) in
    let inverse_inertia = if fixated then 0. else 1. /. (inertia *. density) in
    let body =
      write_body
        dt
        ~max_vertices
        slot
        l.state.polygon
        ~position
        ~rotation
        ~velocity
        ~angular_velocity
        ~inverse_mass
        ~inverse_inertia
        ~friction
        ~restitution
        ~mode
        ~active:1.
        ~n_vertices
        ~vertices:(padded_xy ~max_vertices (flatten_xy relative))
        ~radius:0.
    in
    let state =
      { l.state with
        polygon = body
      ; role = { l.state.role with polygon = write_int slot role l.state.role.polygon }
      ; density =
          { l.state.density with
            polygon = write_float dt slot density l.state.density.polygon
          }
      }
    in
    { l with state }, slot, slot

let add_rectangle
      l
      ~position
      ~dimensions
      ?rotation
      ?velocity
      ?angular_velocity
      ?density
      ?friction
      ?restitution
      ?mode
      ?fixated
      ?role
      ()
  =
  let w, h = dimensions in
  let half_w = w /. 2.
  and half_h = h /. 2. in
  let vertices =
    [| -.half_w, half_h; half_w, half_h; half_w, -.half_h; -.half_w, -.half_h |]
  in
  add_polygon
    l
    ~position
    ~vertices
    ?rotation
    ?velocity
    ?angular_velocity
    ?density
    ?friction
    ?restitution
    ?mode
    ?fixated
    ?role
    ()

let add_circle
      l
      ~position
      ~radius
      ?(rotation = 0.)
      ?(velocity = 0., 0.)
      ?(angular_velocity = 0.)
      ?(density = 1.)
      ?(friction = 1.)
      ?(restitution = 0.)
      ?(mode = 1)
      ?(fixated = false)
      ?(role = 0)
      ()
  =
  let dt = dtype l in
  let max_vertices = l.spec.Spec.max_vertices in
  let slot =
    free_slot ~fn:"add_circle" ~noun:"circle" (Nx.to_array l.state.circle.active)
  in
  (* The reference's closed form: [m = π r² ρ] and [I = π r⁴ ρ / 4]. *)
  let area = Float.pi *. radius *. radius in
  let inertia = Float.pi *. radius *. radius *. radius *. radius /. 4. in
  let inverse_mass = if fixated then 0. else 1. /. (area *. density) in
  let inverse_inertia = if fixated then 0. else 1. /. (inertia *. density) in
  let body =
    write_body
      dt
      ~max_vertices
      slot
      l.state.circle
      ~position
      ~rotation
      ~velocity
      ~angular_velocity
      ~inverse_mass
      ~inverse_inertia
      ~friction
      ~restitution
      ~mode
      ~active:1.
      ~n_vertices:0
      ~vertices:(padded_xy ~max_vertices [||])
      ~radius
  in
  let state =
    { l.state with
      circle = body
    ; role = { l.state.role with circle = write_int slot role l.state.role.circle }
    ; density =
        { l.state.density with
          circle = write_float dt slot density l.state.density.circle
        }
    }
  in
  { l with state }, slot, l.spec.Spec.num_polygons + slot

let add_joint
      l
      ~a
      ~b
      ~a_position
      ~b_position
      ?(motor_on = false)
      ?(motor_speed = 1.)
      ?(motor_power = 1.)
      ?(fixed = false)
      ?limits
      ?(channel = 0)
      ?(automatic = false)
      ()
  =
  let dt = dtype l in
  let shapes = num_shapes l in
  check_shape_index ~fn:"add_joint" ~field:"a_index" ~index:a ~bound:shapes;
  check_shape_index ~fn:"add_joint" ~field:"b_index" ~index:b ~bound:shapes;
  let slot = free_slot ~fn:"add_joint" ~noun:"joint" (Nx.to_array l.state.joint.active) in
  let limited, min_rotation, max_rotation =
    match limits with
    | Some (lo, hi) -> true, lo, hi
    | None -> false, -.Float.pi, Float.pi
  in
  let attach = world_attach_point l ~index:a ~local:a_position in
  let joint =
    { Joint.a_index = write_int slot a l.state.joint.Joint.a_index
    ; b_index = write_int slot b l.state.joint.Joint.b_index
    ; a_position = write_pair dt slot a_position l.state.joint.Joint.a_position
    ; b_position = write_pair dt slot b_position l.state.joint.Joint.b_position
    ; global_position = Nx.set [ Nx.I slot ] attach l.state.joint.Joint.global_position
    ; active = write_float dt slot 1. l.state.joint.Joint.active
    ; acc_impulse = write_pair dt slot (0., 0.) l.state.joint.Joint.acc_impulse
    ; acc_angular_impulse = write_float dt slot 0. l.state.joint.Joint.acc_angular_impulse
    ; motor_speed = write_float dt slot motor_speed l.state.joint.Joint.motor_speed
    ; motor_power = write_float dt slot motor_power l.state.joint.Joint.motor_power
    ; motor_on =
        write_float dt slot (if motor_on then 1. else 0.) l.state.joint.Joint.motor_on
    ; limited =
        write_float dt slot (if limited then 1. else 0.) l.state.joint.Joint.limited
    ; min_rotation = write_float dt slot min_rotation l.state.joint.Joint.min_rotation
    ; max_rotation = write_float dt slot max_rotation l.state.joint.Joint.max_rotation
    ; is_fixed =
        write_float dt slot (if fixed then 1. else 0.) l.state.joint.Joint.is_fixed
    ; rotation = write_float dt slot 0. l.state.joint.Joint.rotation
    }
  in
  let binding =
    { l.state.binding with
      State.Binding.motor = write_int slot channel l.state.binding.State.Binding.motor
    ; motor_auto =
        write_float
          dt
          slot
          (if automatic then 1. else 0.)
          l.state.binding.State.Binding.motor_auto
    }
  in
  let state = { l.state with joint; binding } in
  (* The pin and the contact it holds together would fight, so the two shapes
     it connects can no longer touch. *)
  let state = { state with collision_matrix = State.collision_matrix state } in
  { l with state }, slot

let add_thruster l ~object_index ~position ~rotation ?(power = 1.) ?(channel = 0) () =
  let dt = dtype l in
  let slot =
    free_slot ~fn:"add_thruster" ~noun:"thruster" (Nx.to_array l.state.thruster.active)
  in
  let attach = world_attach_point l ~index:object_index ~local:position in
  let thruster =
    { Thruster.object_index =
        write_int slot object_index l.state.thruster.Thruster.object_index
    ; position = write_pair dt slot position l.state.thruster.Thruster.position
    ; rotation = write_float dt slot rotation l.state.thruster.Thruster.rotation
    ; power = write_float dt slot power l.state.thruster.Thruster.power
    ; global_position =
        Nx.set [ Nx.I slot ] attach l.state.thruster.Thruster.global_position
    ; active = write_float dt slot 1. l.state.thruster.Thruster.active
    }
  in
  let binding =
    { l.state.binding with
      thruster = write_int slot channel l.state.binding.State.Binding.thruster
    }
  in
  { l with state = { l.state with thruster; binding } }, slot

let set_goal l ~shape ~role =
  let spec = l.spec in
  let shapes = num_shapes l in
  if shape < 0 || shape >= shapes
  then
    invalid_arg
      (Printf.sprintf
         "kinetix: Level.set_goal: shape is %d, outside the level's %d shapes"
         shape
         shapes);
  if role < 0 || role >= spec.Spec.num_shape_roles
  then
    invalid_arg
      (Printf.sprintf
         "kinetix: Level.set_goal: shape %d has role %d, outside [0; %d)"
         shape
         role
         spec.Spec.num_shape_roles);
  let state =
    if shape < spec.Spec.num_polygons
    then
      { l.state with
        role = { l.state.role with polygon = write_int shape role l.state.role.polygon }
      }
    else
      { l.state with
        role =
          { l.state.role with
            circle = write_int (shape - spec.Spec.num_polygons) role l.state.role.circle
          }
      }
  in
  { l with state }

let global_index _spec ~polygon = polygon
let global_index_circle spec ~circle = spec.Spec.num_polygons + circle

let count_active flags =
  Array.fold_left (fun n flag -> if Float.equal flag 0. then n else n + 1) 0 flags

let num_active l =
  ( Body.num_active l.state.polygon
  , Body.num_active l.state.circle
  , count_active (Nx.to_array l.state.joint.active)
  , count_active (Nx.to_array l.state.thruster.active) )

(* A stored inverse mass of zero is the engine's static test, not a small
   number: a slot that stores zero must recompute to zero, or the level pins a
   body that its geometry says moves. *)
let tolerance = 1e-3
let absolute_floor = 1e-9

let inverse_agrees ~stored ~recomputed =
  if Float.equal stored 0.
  then Float.equal recomputed 0.
  else
    Float.abs (recomputed -. stored)
    <= tolerance *. Float.max absolute_floor (Float.abs stored)

let check_field ~container ~field ~active ~stored ~recomputed =
  let rec loop i =
    if i = Array.length active
    then Ok ()
    else if Float.equal active.(i) 0.
    then loop (i + 1)
    else if inverse_agrees ~stored:stored.(i) ~recomputed:recomputed.(i)
    then loop (i + 1)
    else
      Error
        (Printf.sprintf
           "kinetix: Level.validate: %s slot %d: %s is %g, its geometry and density give \
            %g"
           container
           i
           field
           stored.(i)
           recomputed.(i))
  in
  loop 0

(* Every active slot's stored inverse mass and inertia, against the ones
   {!State.recompute_mass} derives from the same geometry. *)
let check_mass ~container stored recomputed =
  let active = Nx.to_array stored.Body.active in
  let check = check_field ~container ~active in
  match
    check
      ~field:"inverse_mass"
      ~stored:(Nx.to_array stored.Body.inverse_mass)
      ~recomputed:(Nx.to_array recomputed.Body.inverse_mass)
  with
  | Error _ as e -> e
  | Ok () ->
    check
      ~field:"inverse_inertia"
      ~stored:(Nx.to_array stored.Body.inverse_inertia)
      ~recomputed:(Nx.to_array recomputed.Body.inverse_inertia)

(* The inner checks name themselves, [kinetix: State.validate: …]; a level's
   failure is one message, so drop their prefix and keep this one. *)
let package_prefix = "kinetix: "

let strip_package_prefix message =
  if String.starts_with ~prefix:package_prefix message
  then
    String.sub
      message
      (String.length package_prefix)
      (String.length message - String.length package_prefix)
  else message

let validate l =
  let prefix = "kinetix: Level.validate: " in
  let ( let* ) result next =
    match result with
    | Ok () -> next ()
    | Error message -> Error (prefix ^ strip_package_prefix message)
  in
  let* () = Spec.validate l.spec in
  let* () = Params.validate l.params in
  let* () = State.validate l.state l.spec in
  let recomputed = State.recompute_mass l.state in
  match check_mass ~container:"polygon" l.state.polygon recomputed.polygon with
  | Error _ as e -> e
  | Ok () -> check_mass ~container:"circle" l.state.circle recomputed.circle

let roles_in_use l =
  let add roles (role : int32) =
    let role = Int32.to_int role in
    if role = 0 || List.mem role roles then roles else role :: roles
  in
  let roles = Array.fold_left add [] (Nx.to_array l.state.role.polygon) in
  List.sort Int.compare (Array.fold_left add roles (Nx.to_array l.state.role.circle))

let pp ppf l =
  let polygons, circles, joints, thrusters = num_active l in
  let distance = Reward.distance l.spec l.state |> Nx.item [] in
  let roles = String.concat "; " (List.map string_of_int (roles_in_use l)) in
  Format.fprintf
    ppf
    "%a | active: %d polygons, %d circles, %d joints, %d thrusters | roles: [%s] | goal \
     distance: %g"
    Spec.pp
    l.spec
    polygons
    circles
    joints
    thrusters
    roles
    distance
