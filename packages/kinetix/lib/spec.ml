(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type t =
  { num_polygons : int
  ; num_circles : int
  ; num_joints : int
  ; num_thrusters : int
  ; max_vertices : int
  ; num_static_fixated : int
  ; num_motor_bindings : int
  ; num_thruster_bindings : int
  ; num_shape_roles : int
  ; max_timesteps : int
  ; frame_skip : int
  ; solver_iterations : int
  ; solver_batch : int
  ; warm_start : bool
  ; screen : int * int
  ; downscale : int
  ; pixels_per_unit : int
  ; max_shape_size : float
  }

let default =
  { num_polygons = 12
  ; num_circles = 12
  ; num_joints = 12
  ; num_thrusters = 12
  ; max_vertices = 4
  ; num_static_fixated = 4
  ; num_motor_bindings = 4
  ; num_thruster_bindings = 2
  ; num_shape_roles = 4
  ; max_timesteps = 256
  ; frame_skip = 1
  ; solver_iterations = 10
  ; solver_batch = 16
  ; warm_start = true
  ; screen = 500, 500
  ; downscale = 4
  ; pixels_per_unit = 100
  ; max_shape_size = 2.
  }

let with_capacity num_polygons num_circles num_joints num_thrusters =
  { default with num_polygons; num_circles; num_joints; num_thrusters; frame_skip = 2 }

let small = with_capacity 5 2 1 1
let medium = with_capacity 6 3 2 2
let large = with_capacity 12 4 6 2
let locomotion = with_capacity 10 2 6 1

let equal a b =
  a.num_polygons = b.num_polygons
  && a.num_circles = b.num_circles
  && a.num_joints = b.num_joints
  && a.num_thrusters = b.num_thrusters
  && a.max_vertices = b.max_vertices
  && a.num_static_fixated = b.num_static_fixated
  && a.num_motor_bindings = b.num_motor_bindings
  && a.num_thruster_bindings = b.num_thruster_bindings
  && a.num_shape_roles = b.num_shape_roles
  && a.max_timesteps = b.max_timesteps
  && a.frame_skip = b.frame_skip
  && a.solver_iterations = b.solver_iterations
  && a.solver_batch = b.solver_batch
  && Bool.equal a.warm_start b.warm_start
  && a.screen = b.screen
  && a.downscale = b.downscale
  && a.pixels_per_unit = b.pixels_per_unit
  && Float.equal a.max_shape_size b.max_shape_size

let pp ppf s =
  Format.fprintf
    ppf
    "P=%d C=%d J=%d T=%d V=%d SF=%d MB=%d TB=%d k=%d frame_skip=%d"
    s.num_polygons
    s.num_circles
    s.num_joints
    s.num_thrusters
    s.max_vertices
    s.num_static_fixated
    s.num_motor_bindings
    s.num_thruster_bindings
    s.solver_iterations
    s.frame_skip

let num_shapes s = s.num_polygons + s.num_circles
let num_actions s = s.num_motor_bindings + s.num_thruster_bindings
let triangular n = n * (n - 1) / 2

let num_manifolds s =
  let rr = triangular s.num_polygons - triangular s.num_static_fixated in
  let cr = s.num_circles * s.num_polygons in
  let cc = triangular s.num_circles in
  rr, cr, cc

let batches ~batch n = (n + batch - 1) / batch

let num_solver_batches s =
  let rr, cr, cc = num_manifolds s in
  let batch = max 1 s.solver_batch in
  batches ~batch rr, batches ~batch cr, batches ~batch cc

let num_incident_slots s =
  let rr, cr, cc = num_manifolds s in
  (2 * rr) + cr + cc

let validate s =
  let fail fmt = Format.kasprintf (fun m -> Error m) fmt in
  if s.num_polygons < 3
  then fail "num_polygons is %d: a world needs three to be a box" s.num_polygons
  else if s.num_circles < 0
  then fail "num_circles is %d" s.num_circles
  else if s.num_joints < 0
  then fail "num_joints is %d" s.num_joints
  else if s.num_thrusters < 0
  then fail "num_thrusters is %d" s.num_thrusters
  else if s.max_vertices < 3
  then fail "max_vertices is %d: a polygon has at least three" s.max_vertices
  else if s.num_static_fixated < 0 || s.num_static_fixated > s.num_polygons
  then fail "num_static_fixated is %d outside [0; %d]" s.num_static_fixated s.num_polygons
  else if s.num_motor_bindings < 1
  then fail "num_motor_bindings is %d" s.num_motor_bindings
  else if s.num_thruster_bindings < 0
  then fail "num_thruster_bindings is %d" s.num_thruster_bindings
  else if s.num_shape_roles < 1
  then fail "num_shape_roles is %d" s.num_shape_roles
  else if s.max_timesteps < 1
  then fail "max_timesteps is %d" s.max_timesteps
  else if s.frame_skip < 1
  then fail "frame_skip is %d" s.frame_skip
  else if s.solver_iterations < 1
  then fail "solver_iterations is %d" s.solver_iterations
  else if s.solver_batch < 1
  then fail "solver_batch is %d" s.solver_batch
  else (
    let width, height = s.screen in
    if width < s.downscale || height < s.downscale
    then fail "screen is %dx%d, smaller than the downscale %d" width height s.downscale
    else if s.downscale < 1
    then fail "downscale is %d" s.downscale
    else if s.pixels_per_unit < 1
    then fail "pixels_per_unit is %d" s.pixels_per_unit
    else if (not (Float.is_finite s.max_shape_size)) || s.max_shape_size <= 0.
    then fail "max_shape_size is %g" s.max_shape_size
    else Ok ())
