(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type config =
  { iterations : int
  ; warm_start : bool
  }

let config ?iterations ?warm_start spec =
  { iterations = Option.value iterations ~default:spec.Spec.solver_iterations
  ; warm_start = Option.value warm_start ~default:spec.Spec.warm_start
  }

let iterations c = c.iterations
let warm_start c = c.warm_start

let program () =
  Nx.Ptree.(
    Params.Physics.ptree ()
    @-> State.ptree ()
    @-> Action.ptree ()
    @-> returns (State.ptree ()))

(* A compiled step holds the program itself, not the recipe for it: [Rune.jit]
   caches its programs inside the value it returns, so a [run] that called it
   would compile on every step. The dtype and the device are the program's, as
   ADR 3 says — one program per (dtype, device) — and the parameters it is
   compiled from are the witness that names them. *)
type ('s, 'd) t =
  { program :
      ('s, 'd) Params.physics -> ('s, 'd) State.s -> ('s, 'd) Action.c -> ('s, 'd) State.s
  ; spec : Spec.t
  }

(* {1 Body views}

   Motors, thrusters and gravity all act on the two containers as one array of
   shapes, for the same reason the solver does: a joint or a thruster names a
   global shape index and does not know which container it belongs to. *)

let velocities (t : ('s, 'd) State.s) =
  ( Nx.concatenate ~axis:0 [ t.polygon.velocity; t.circle.velocity ]
  , Nx.concatenate ~axis:0 [ t.polygon.angular_velocity; t.circle.angular_velocity ] )

let set_velocities (t : ('s, 'd) State.s) (velocity, angular_velocity) =
  let polygons = (Nx.shape t.polygon.rotation).(0) in
  let cut x = Nx.slice [ Nx.R (0, polygons) ] x in
  let tail x =
    let n = (Nx.shape x).(0) in
    Nx.slice [ Nx.R (polygons, n) ] x
  in
  { t with
    State.polygon =
      { t.polygon with velocity = cut velocity; angular_velocity = cut angular_velocity }
  ; circle =
      { t.circle with velocity = tail velocity; angular_velocity = tail angular_velocity }
  }

let gather (t : ('s, 'd) State.s) field positions =
  Vec2.gather_rows positions (Nx.concatenate ~axis:0 [ field t.polygon; field t.circle ])

(* {1 Stages} *)

(* Gravity is integrated into the velocity of every body that has mass; a
   fixated body is one whose inverse mass is exactly zero. *)
let gravity physics (t : ('s, 'd) State.s) =
  let dt = physics.Params.Physics.dt in
  let velocity, angular_velocity = velocities t in
  let mass = Nx.concatenate ~axis:0 [ t.polygon.inverse_mass; t.circle.inverse_mass ] in
  let mobile = Vec2.indicator mass (Nx.not_equal_s mass 0.) in
  let acceleration =
    Nx.mul
      (Nx.mul (Nx.unsqueeze ~axes:[ 0 ] t.gravity) dt)
      (Nx.unsqueeze ~axes:[ -1 ] mobile)
  in
  set_velocities t (Nx.add velocity acceleration, angular_velocity)

let motors physics (t : ('s, 'd) State.s) (control : ('s, 'd) Action.c) =
  let dt = physics.Params.Physics.dt in
  let joint = t.joint in
  let count = (Nx.shape joint.a_index).(0) in
  if count = 0
  then t
  else (
    let a = joint.a_index
    and b = joint.b_index in
    let im_a = gather t (fun b -> b.inverse_mass) a
    and im_b = gather t (fun b -> b.inverse_mass) b
    and ii_a = gather t (fun b -> b.inverse_inertia) a
    and ii_b = gather t (fun b -> b.inverse_inertia) b
    and ang_a = gather t (fun b -> b.angular_velocity) a
    and ang_b = gather t (fun b -> b.angular_velocity) b
    and rot_a = gather t (fun b -> b.rotation) a
    and rot_b = gather t (fun b -> b.rotation) b
    and active_a = gather t (fun b -> b.active) a
    and active_b = gather t (fun b -> b.active) b in
    let action = control.Action.motor in
    let resolve =
      Nx.mul
        (Vec2.indicator action (Nx.not_equal_s (Nx.add im_a im_b) 0.))
        (Nx.mul
           (Nx.mul joint.active (Nx.mul active_a active_b))
           (Nx.mul
              joint.motor_on
              (Nx.mul
                 (Vec2.indicator action (Nx.not_equal_s action 0.))
                 (Nx.sub (Nx.ones_like joint.is_fixed) joint.is_fixed))))
    in
    let axial_mass =
      Nx.div (Nx.ones_like (Nx.add ii_a ii_b)) (Vec2.zero_to_one (Nx.add ii_a ii_b))
    in
    let power =
      Nx.mul
        (Nx.mul (Nx.mul physics.Params.Physics.base_motor_power joint.motor_power) dt)
        axial_mass
    in
    let target =
      Nx.sub
        (Nx.sub ang_b ang_a)
        (Nx.mul (Nx.mul joint.motor_speed action) physics.Params.Physics.base_motor_speed)
    in
    let torque = Nx.tanh (Nx.mul target physics.Params.Physics.motor_decay) in
    (* The motor gives up as it approaches a joint limit, and recovers its full
       power when it pushes away from one. *)
    let relative = Nx.sub (Nx.sub rot_b rot_a) joint.rotation in
    let limit = physics.Params.Physics.motor_joint_limit in
    let inside =
      Nx.minimum
        (Nx.maximum relative (Nx.add joint.min_rotation limit))
        (Nx.sub joint.max_rotation limit)
    in
    let excess = Nx.sub relative inside in
    let attenuation =
      Nx.where
        (Nx.logical_or (Nx.equal_s excess 0.) (Nx.equal_s joint.limited 0.))
        (Nx.ones_like excess)
        (Nx.maximum
           (Nx.sub
              (Nx.ones_like excess)
              (Nx.abs (Nx.div excess (Vec2.zero_to_one limit))))
           (Nx.zeros_like excess))
    in
    let away =
      Vec2.indicator excess (Nx.not_equal (Vec2.sign_of excess) (Vec2.sign_of action))
    in
    let power = Nx.mul (Nx.mul power (Nx.maximum attenuation away)) resolve in
    let delta_a = Nx.mul (Nx.mul power torque) ii_a in
    let delta_b = Nx.neg (Nx.mul (Nx.mul power torque) ii_b) in
    let velocity, angular_velocity = velocities t in
    let angular_velocity =
      Vec2.scatter_rows b delta_b (Vec2.scatter_rows a delta_a angular_velocity)
    in
    set_velocities t (velocity, angular_velocity))

let thrusters physics (t : ('s, 'd) State.s) (control : ('s, 'd) Action.c) =
  let dt = physics.Params.Physics.dt in
  let thruster = t.thruster in
  let count = (Nx.shape thruster.object_index).(0) in
  if count = 0
  then t
  else (
    let parent = thruster.object_index in
    let im = gather t (fun b -> b.inverse_mass) parent
    and ii = gather t (fun b -> b.inverse_inertia) parent
    and rotation = gather t (fun b -> b.rotation) parent in
    let offset = Vec2.rot rotation thruster.position in
    let angle = Nx.add thruster.rotation rotation in
    let direction = Vec2.of_xy (Nx.cos angle) (Nx.sin angle) in
    let throttle = Nx.mul control.Action.thruster thruster.active in
    let force =
      Nx.mul
        (Nx.mul
           (Nx.mul thruster.power throttle)
           physics.Params.Physics.base_thruster_power)
        dt
    in
    let force = Nx.mul force (Nx.ones_like im) in
    let delta_angle = Nx.mul (Nx.mul ii (Vec2.cross offset direction)) force in
    let delta_velocity = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] (Nx.mul im force)) direction in
    let velocity, angular_velocity = velocities t in
    set_velocities
      t
      ( Vec2.scatter_rows parent delta_velocity velocity
      , Vec2.scatter_rows parent delta_angle angular_velocity ))

let advance physics (t : ('s, 'd) State.s) =
  let dt = physics.Params.Physics.dt in
  let integrate (body : ('s, 'd) Body.b) =
    { body with
      Body.position = Nx.add body.position (Nx.mul body.velocity dt)
    ; rotation = Nx.add body.rotation (Nx.mul body.angular_velocity dt)
    }
  in
  let t = { t with State.polygon = integrate t.polygon; circle = integrate t.circle } in
  let t = State.clip t physics in
  (* The thruster cache is the only one a step refreshes; the joint cache is the
     solver's, slot by slot. *)
  let thruster = t.thruster in
  if (Nx.shape thruster.object_index).(0) = 0
  then t
  else (
    let parent = thruster.object_index in
    let position = gather t (fun b -> b.position) parent
    and rotation = gather t (fun b -> b.rotation) parent in
    let global_position = Nx.add position (Vec2.rot rotation thruster.position) in
    { t with State.thruster = { thruster with global_position } })

let step config pairing physics (t : ('s, 'd) State.s) (control : ('s, 'd) Action.c) =
  let t = gravity physics t in
  (* The manifolds are built after gravity and before the motors, so a
     restitution target includes one step of the fall. *)
  let t = Collision.manifolds pairing t in
  let t = motors physics t control in
  let t = thrusters physics t control in
  let t = if warm_start config then Solver.warm_start ~pairing t else t in
  let t =
    Solver.iterate
      ~iterations:(iterations config)
      ~pairing
      ~batch:(Pairing.spec pairing).Spec.solver_batch
      physics
      t
  in
  (* Without warm starting the previous step's impulses are never applied, so
     the accumulators the sweep left behind are dead: nothing reads them until
     a manifold is built, and that is the next step's. *)
  advance physics t

let compile config pairing (physics : ('s, 'd) Params.physics) =
  (* [physics] names the dtype and the device and is not read: the traced
     function is polymorphic and the annotation is what instantiates it. *)
  ignore physics;
  { program =
      Rune.jit (program ()) (fun params state control ->
        step config pairing params state control)
  ; spec = Pairing.spec pairing
  }

let spec t = t.spec

let shape_key spec =
  Printf.sprintf
    "p%d_c%d_j%d_t%d_v%d_sf%d_mb%d_tb%d_k%d_ws%d"
    spec.Spec.num_polygons
    spec.Spec.num_circles
    spec.Spec.num_joints
    spec.Spec.num_thrusters
    spec.Spec.max_vertices
    spec.Spec.num_static_fixated
    spec.Spec.num_motor_bindings
    spec.Spec.num_thruster_bindings
    spec.Spec.solver_iterations
    (Bool.to_int spec.Spec.warm_start)

let run t params state control = t.program params state control

let replay config pairing physics t controls =
  let compiled = compile config pairing physics in
  let count = Array.length controls in
  let states = Array.make (count + 1) t in
  for i = 0 to count - 1 do
    states.(i + 1) <- run compiled physics states.(i) controls.(i)
  done;
  states
