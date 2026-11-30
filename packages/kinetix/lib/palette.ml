(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type rgb = float * float * float

let num_roles = 4
let background = 255., 255., 255.
let fixated = 80., 80., 80.
let role_colours = [| 160., 160., 160.; 0., 204., 0.; 0., 102., 204.; 255., 102., 102. |]

let joint_colours =
  [| 255., 255., 255.; 255., 255., 0.; 255., 0., 255.; 0., 255., 255.; 255., 153., 51. |]

let of_role role =
  if role < 0 || role >= Array.length role_colours
  then
    invalid_arg
      (Printf.sprintf
         "kinetix: Palette.of_role: role %d is outside [0; %d)"
         role
         (Array.length role_colours));
  role_colours.(role)

let of_shape ~role ~inverse_mass =
  let r, g, b = of_role role in
  if Float.equal inverse_mass 0.
  then if role = 0 then fixated else 0.5 *. r, 0.5 *. g, 0.5 *. b
  else r, g, b

let joint binding =
  if binding < 0
  then joint_colours.(0)
  else if binding >= Array.length joint_colours - 1
  then joint_colours.(Array.length joint_colours - 1)
  else joint_colours.(binding + 1)

let thruster binding =
  joint_colours.(1 + (max 0 binding mod (Array.length joint_colours - 1)))

let to_array (r, g, b) = [| r; g; b |]
let normalize (r, g, b) = r /. 255., g /. 255., b /. 255.
