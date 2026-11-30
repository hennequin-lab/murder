(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type t =
  { name : string
  ; spec : Spec.t
  ; levels : string list
  }

let pp ppf t =
  Format.fprintf ppf "%s (%d levels, %a)" t.name (List.length t.levels) Spec.pp t.spec

let s_levels =
  [ "h0_weak_thrust"
  ; "h1_thrust_over_ball"
  ; "h2_one_wheel_car"
  ; "h3_point_the_thruster"
  ; "h4_thrust_aim"
  ; "h5_rotate_fall"
  ; "h6_unicycle_right"
  ; "h7_unicycle_left"
  ; "h8_unicycle_balance"
  ; "h9_explode_then_thrust_over"
  ]

let m_levels =
  [ "h0_unicycle"
  ; "h1_car_left"
  ; "h2_car_right"
  ; "h3_car_thrust"
  ; "h4_thrust_the_needle"
  ; "h5_angry_birds"
  ; "h6_thrust_over"
  ; "h7_car_flip"
  ; "h8_weird_vehicle"
  ; "h9_spin_the_right_way"
  ; "h10_thrust_right_easy"
  ; "h11_thrust_left_easy"
  ; "h12_thrustfall_left"
  ; "h13_thrustfall_right"
  ; "h14_thrustblock"
  ; "h15_thrustshoot"
  ; "h16_thrustcontrol_right"
  ; "h17_thrustcontrol_left"
  ; "h18_thrust_right_very_easy"
  ; "h19_thrust_left_very_easy"
  ; "arm_left"
  ; "arm_right"
  ; "arm_up"
  ; "arm_hard"
  ]

let l_levels =
  [ "h0_angrybirds"
  ; "h1_car_left"
  ; "h2_car_ramp"
  ; "h3_car_right"
  ; "h4_cartpole"
  ; "h5_flappy_bird"
  ; "h6_lorry"
  ; "h7_maze_1"
  ; "h8_maze_2"
  ; "h9_morph_direction"
  ; "h10_morph_direction_2"
  ; "h11_obstacle_avoidance"
  ; "h12_platformer_1"
  ; "h13_platformer_2"
  ; "h14_simple_thruster"
  ; "h15_swing_up"
  ; "h16_thruster_goal"
  ; "h17_unicycle"
  ; "hard_beam_balance"
  ; "hard_cartpole_thrust"
  ; "hard_cartpole_wheels"
  ; "hard_lunar_lander"
  ; "hard_pinball"
  ; "grasp_hard"
  ; "grasp_easy"
  ; "mjc_half_cheetah"
  ; "mjc_half_cheetah_easy"
  ; "mjc_hopper"
  ; "mjc_hopper_easy"
  ; "mjc_swimmer"
  ; "mjc_walker"
  ; "mjc_walker_easy"
  ; "car_launch"
  ; "car_swing_around"
  ; "chain_lander"
  ; "chain_thrust"
  ; "gears"
  ; "lever_puzzle"
  ; "pr"
  ; "rail"
  ]

let mujoco_levels =
  [ "mjc_half_cheetah"
  ; "mjc_half_cheetah_easy"
  ; "mjc_hopper"
  ; "mjc_hopper_easy"
  ; "mjc_swimmer"
  ; "mjc_walker"
  ; "mjc_walker_easy"
  ]

let all =
  [ { name = "s"; spec = Spec.small; levels = s_levels }
  ; { name = "m"; spec = Spec.medium; levels = m_levels }
  ; { name = "l"; spec = Spec.large; levels = l_levels }
  ; { name = "mujoco"; spec = Spec.large; levels = mujoco_levels }
  ]

let of_name name =
  match List.find_opt (fun s -> String.equal s.name name) all with
  | Some s -> Ok s
  | None ->
    Format.kasprintf
      (fun m -> Error m)
      "%s is not a level suite: expected one of %s"
      name
      (String.concat ", " (List.map (fun s -> s.name) all))

let data_dir = Level_io.data_dir

(* A suite is one capacity, so its levels are read at that capacity's dtype and
   expanded into the suite's own spec: a small level evaluated with the large
   buffers is the reference's [expand_env_state], and it is why [all] can run
   every level at one capacity. *)
let load ?(data_dir = data_dir) suite =
  let read name =
    let path = Filename.concat data_dir (suite.name ^ "/" ^ name ^ ".json") in
    let path =
      (* The [all] suite names levels without their set, so it looks in each of
         the three directories in turn. *)
      if Sys.file_exists path
      then path
      else (
        let candidates =
          List.map
            (fun d -> Filename.concat data_dir (d ^ "/" ^ name ^ ".json"))
            [ "s"; "m"; "l" ]
        in
        match List.find_opt Sys.file_exists candidates with
        | Some path -> path
        | None -> path)
    in
    Level_io.read Nx.float32 path
  in
  try
    let levels =
      List.map
        (fun name ->
           let level = read name in
           let level =
             if Spec.equal level.Level.spec suite.spec
             then level
             else Level_io.expand level suite.spec
           in
           level)
        suite.levels
    in
    Ok (Array.of_list levels)
  with
  | Sys_error message -> Error message
  | Invalid_argument message -> Error message
