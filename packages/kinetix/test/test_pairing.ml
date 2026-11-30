(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Kinetix

let test_counts () =
  List.iter
    (fun spec ->
       let p = Pairing.create spec in
       let rr, cr, cc = Spec.num_manifolds spec in
       equal ~msg:"rr" int rr (Array.length (Pairing.polygon_polygon p));
       equal ~msg:"cr" int cr (Array.length (Pairing.circle_polygon p));
       equal ~msg:"cc" int cc (Array.length (Pairing.circle_circle p)))
    [ Spec.small; Spec.medium; Spec.large ]

let test_fixture_never_self_collides () =
  let p = Pairing.create Spec.large in
  let sf = Spec.large.Spec.num_static_fixated in
  Array.iter
    (fun (a, b) ->
       is_false ~msg:"both fixated" (a < sf && b < sf);
       is_true ~msg:"ordered" (a < b))
    (Pairing.polygon_polygon p)

let test_no_duplicates () =
  let p = Pairing.create Spec.small in
  let seen = Hashtbl.create 16 in
  Array.iter (fun pair -> Hashtbl.replace seen pair ()) (Pairing.polygon_polygon p);
  Array.iter
    (fun pair ->
       is_false ~msg:"seen twice" (Hashtbl.mem seen pair);
       Hashtbl.replace seen pair ())
    (Array.map (fun (a, b) -> b, a) (Pairing.polygon_polygon p))

let test_global_indices () =
  let spec = Spec.small in
  let p = Pairing.create spec in
  Array.iter
    (fun (_, poly) -> is_true ~msg:"polygon slot" (poly < spec.Spec.num_polygons))
    (Pairing.shape_indices p `Circle_polygon);
  Array.iter
    (fun (c, _) -> is_true ~msg:"circle index" (c >= spec.Spec.num_polygons))
    (Pairing.shape_indices p `Circle_polygon)

let () =
  ignore
  @@ run
       "pairing"
       [ test "pair counts are the manifold counts" test_counts
       ; test
           "no pair of two fixture polygons is a candidate"
           test_fixture_never_self_collides
       ; test "a polygon pair appears once" test_no_duplicates
       ; test "global shape indices offset circles" test_global_indices
       ]
