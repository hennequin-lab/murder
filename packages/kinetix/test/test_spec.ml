(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Kinetix

let test_capacities () =
  let check name spec p c j t =
    equal ~msg:name int p spec.Spec.num_polygons;
    equal ~msg:name int c spec.Spec.num_circles;
    equal ~msg:name int j spec.Spec.num_joints;
    equal ~msg:name int t spec.Spec.num_thrusters
  in
  check "s" Spec.small 5 2 1 1;
  check "m" Spec.medium 6 3 2 2;
  check "l" Spec.large 12 4 6 2;
  check "locomotion" Spec.locomotion 10 2 6 1

let test_presets_validate () =
  List.iter
    (fun s -> is_ok ~msg:"valid" (Spec.validate s))
    [ Spec.default; Spec.small; Spec.medium; Spec.large; Spec.locomotion ]

let test_action_width () =
  equal int 6 (Spec.num_actions Spec.large);
  equal int 6 (Spec.num_actions Spec.small)

let test_manifold_counts () =
  let rr, cr, cc = Spec.num_manifolds Spec.large in
  equal int 60 rr;
  (* 12 polygons, 4 circles, 4 fixated: 66 - 6, 4 × 12, 4 × 3 / 2 *)
  equal int 48 cr;
  equal int 6 cc

let test_refuses_tiny () =
  let bad = { Spec.large with num_polygons = 2 } in
  is_error ~msg:"refused" (Spec.validate bad)

let () =
  ignore
  @@ run
       "spec"
       [ test "s/m/l capacities are the reference's" test_capacities
       ; test "every preset validates" test_presets_validate
       ; test "the action width is the bindings" test_action_width
       ; test "manifold counts at the large capacity" test_manifold_counts
       ; test "a capacity smaller than the fixture is refused" test_refuses_tiny
       ]
