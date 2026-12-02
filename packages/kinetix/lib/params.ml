(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Physics = struct
  type ('a, 'd) t =
    { dt : 'a
    ; slop : 'a
    ; baumgarte_joint_v : 'a
    ; baumgarte_joint_p : 'a
    ; baumgarte_fixed_joint_v : 'a
    ; baumgarte_joint_limit_v : 'a
    ; baumgarte_collision : 'a
    ; joint_stiffness : 'a
    ; clip_position : 'a
    ; clip_velocity : 'a
    ; clip_angular_velocity : 'a
    ; base_motor_speed : 'a
    ; base_motor_power : 'a
    ; base_thruster_power : 'a
    ; motor_decay : 'a
    ; motor_joint_limit : 'a
    ; base_friction : 'a
    }
  [@@deriving ptree]

  let map f p =
    { dt = f p.dt
    ; slop = f p.slop
    ; baumgarte_joint_v = f p.baumgarte_joint_v
    ; baumgarte_joint_p = f p.baumgarte_joint_p
    ; baumgarte_fixed_joint_v = f p.baumgarte_fixed_joint_v
    ; baumgarte_joint_limit_v = f p.baumgarte_joint_limit_v
    ; baumgarte_collision = f p.baumgarte_collision
    ; joint_stiffness = f p.joint_stiffness
    ; clip_position = f p.clip_position
    ; clip_velocity = f p.clip_velocity
    ; clip_angular_velocity = f p.clip_angular_velocity
    ; base_motor_speed = f p.base_motor_speed
    ; base_motor_power = f p.base_motor_power
    ; base_thruster_power = f p.base_thruster_power
    ; motor_decay = f p.motor_decay
    ; motor_joint_limit = f p.motor_joint_limit
    ; base_friction = f p.base_friction
    }

  type ('a, 'd) desc = ('a, 'd) t

  module Desc = struct
    type ('a, 'd) t = ('a, 'd) desc

    let walk = walk
  end

  let ptree () = Nx.Ptree.instantiate (module Desc)

  (* The table of doc/notes/01-jax2d-physics.md §7.1: Jax2D's SimParams. *)
  let default dt =
    { dt = Nx.scalar dt (1. /. 60.)
    ; slop = Nx.scalar dt 0.01
    ; baumgarte_joint_v = Nx.scalar dt 2.
    ; baumgarte_joint_p = Nx.scalar dt 0.7
    ; baumgarte_fixed_joint_v = Nx.scalar dt 2.
    ; baumgarte_joint_limit_v = Nx.scalar dt 5.
    ; baumgarte_collision = Nx.scalar dt 0.2
    ; joint_stiffness = Nx.scalar dt 0.6
    ; clip_position = Nx.scalar dt 15.
    ; clip_velocity = Nx.scalar dt 100.
    ; clip_angular_velocity = Nx.scalar dt 50.
    ; base_motor_speed = Nx.scalar dt 6.
    ; base_motor_power = Nx.scalar dt 900.
    ; base_thruster_power = Nx.scalar dt 10.
    ; motor_decay = Nx.scalar dt 0.1
    ; motor_joint_limit = Nx.scalar dt 0.1
    ; base_friction = Nx.scalar dt 0.4
    }

  let cast dt = map (Nx.cast dt)
end

module Task = struct
  type ('a, 'd) t = { dense_reward_scale : 'a } [@@deriving ptree]
  type ('a, 'd) desc = ('a, 'd) t

  module Desc = struct
    type ('a, 'd) t = ('a, 'd) desc

    let walk = walk
  end

  let ptree () = Nx.Ptree.instantiate (module Desc)

  (* Kinetix's EnvParams records 0.1; its environment configs use 0.2. The
     recorded value is what a level file holds, so it is the default here. *)
  let default dt = { dense_reward_scale = Nx.scalar dt 0.1 }
end

type ('a, 'd) t =
  { physics : ('a, 'd) Physics.t
  ; task : ('a, 'd) Task.t
  }
[@@deriving ptree]

type ('s, 'd) physics = ((float, 's, 'd) Nx.t, 'd) Physics.t
type ('s, 'd) task = ((float, 's, 'd) Nx.t, 'd) Task.t
type ('s, 'd) p = ((float, 's, 'd) Nx.t, 'd) t
type 'd f32 = (Nx.float32_elt, 'd) p
type ('a, 'd) desc = ('a, 'd) t

module Desc = struct
  type ('a, 'd) t = ('a, 'd) desc

  let walk = walk
end

let ptree () = Nx.Ptree.instantiate (module Desc)
let default dt = { physics = Physics.default dt; task = Task.default dt }

let with_dense_reward_scale p s =
  { p with task = { dense_reward_scale = Nx.scalar_like p.task.dense_reward_scale s } }

let cast dt p =
  { physics = Physics.cast dt p.physics
  ; task = { dense_reward_scale = Nx.cast dt p.task.dense_reward_scale }
  }

let place : type s e dev. e Nx.Placement.t -> (s, dev) p -> (s, e) p =
  fun pl p -> Nx.Ptree.place (module Desc) pl p

let dtype (p : ('s, _) p) = Nx.dtype p.physics.dt

let scalars p =
  let open Physics in
  [ p.physics.dt
  ; p.physics.slop
  ; p.physics.baumgarte_joint_v
  ; p.physics.baumgarte_joint_p
  ; p.physics.baumgarte_fixed_joint_v
  ; p.physics.baumgarte_joint_limit_v
  ; p.physics.baumgarte_collision
  ; p.physics.joint_stiffness
  ; p.physics.clip_position
  ; p.physics.clip_velocity
  ; p.physics.clip_angular_velocity
  ; p.physics.base_motor_speed
  ; p.physics.base_motor_power
  ; p.physics.base_thruster_power
  ; p.physics.motor_decay
  ; p.physics.motor_joint_limit
  ; p.physics.base_friction
  ; p.task.dense_reward_scale
  ]

let equal a b =
  List.for_all2
    (fun x y -> Float.equal (Nx.item [] x) (Nx.item [] y))
    (scalars a)
    (scalars b)

let validate p =
  let fail fmt = Format.kasprintf (fun m -> Error m) fmt in
  let v = Nx.item [] in
  let dt = v p.physics.dt in
  let non_negative name x = if x < 0. then fail "%s is %g" name x else Ok () in
  if (not (Float.is_finite dt)) || dt <= 0.
  then fail "dt is %g: a step needs a positive timestep" dt
  else if v p.task.dense_reward_scale < 0.
  then fail "dense_reward_scale is %g" (v p.task.dense_reward_scale)
  else if v p.physics.clip_position <= 0.
  then fail "clip_position is %g" (v p.physics.clip_position)
  else
    List.fold_left
      (fun acc (name, x) ->
         match acc with
         | Ok () -> non_negative name x
         | Error _ as e -> e)
      (Ok ())
      [ "slop", v p.physics.slop
      ; "baumgarte_joint_v", v p.physics.baumgarte_joint_v
      ; "baumgarte_joint_p", v p.physics.baumgarte_joint_p
      ; "baumgarte_fixed_joint_v", v p.physics.baumgarte_fixed_joint_v
      ; "baumgarte_joint_limit_v", v p.physics.baumgarte_joint_limit_v
      ; "baumgarte_collision", v p.physics.baumgarte_collision
      ; "joint_stiffness", v p.physics.joint_stiffness
      ; "clip_velocity", v p.physics.clip_velocity
      ; "clip_angular_velocity", v p.physics.clip_angular_velocity
      ; "base_motor_speed", v p.physics.base_motor_speed
      ; "base_motor_power", v p.physics.base_motor_power
      ; "base_thruster_power", v p.physics.base_thruster_power
      ; "motor_decay", v p.physics.motor_decay
      ; "motor_joint_limit", v p.physics.motor_joint_limit
      ; "base_friction", v p.physics.base_friction
      ]

let pp ppf p =
  Format.fprintf
    ppf
    "dt=%g slop=%g Kp=%g Kc=%g motor_speed=%g motor_power=%g thruster=%g dense=%g"
    (Nx.item [] p.physics.dt)
    (Nx.item [] p.physics.slop)
    (Nx.item [] p.physics.baumgarte_joint_p)
    (Nx.item [] p.physics.baumgarte_collision)
    (Nx.item [] p.physics.base_motor_speed)
    (Nx.item [] p.physics.base_motor_power)
    (Nx.item [] p.physics.base_thruster_power)
    (Nx.item [] p.task.dense_reward_scale)
