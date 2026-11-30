(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type kind =
  [ `Polygon_polygon
  | `Circle_polygon
  | `Circle_circle
  ]

type t =
  { spec : Spec.t
  ; num_polygons : int
  ; polygon_polygon : (int * int) array
  ; circle_polygon : (int * int) array
  ; circle_circle : (int * int) array
  }

(* The order matters: an impulse applied to slot k is applied in that order and
   Gauss-Seidel is order-dependent, so these loops are Jax2D's and not a tidier
   arrangement of the same set. *)
let create spec =
  let p = spec.Spec.num_polygons in
  let c = spec.Spec.num_circles in
  let sf = spec.Spec.num_static_fixated in
  let polygon_polygon =
    let acc = ref [] in
    for r1 = 0 to p - 1 do
      for r2 = r1 + 1 to p - 1 do
        if not (r1 < sf && r2 < sf) then acc := (r1, r2) :: !acc
      done
    done;
    Array.of_list (List.rev !acc)
  in
  let circle_polygon = Array.init (c * p) (fun k -> k / p, k mod p) in
  let circle_circle =
    let acc = ref [] in
    for c1 = 0 to c - 1 do
      for c2 = c1 + 1 to c - 1 do
        acc := (c1, c2) :: !acc
      done
    done;
    Array.of_list (List.rev !acc)
  in
  { spec; num_polygons = p; polygon_polygon; circle_polygon; circle_circle }

let spec t = t.spec
let polygon_polygon t = t.polygon_polygon
let circle_polygon t = t.circle_polygon
let circle_circle t = t.circle_circle

let shape_indices t = function
  | `Polygon_polygon -> t.polygon_polygon
  | `Circle_polygon -> Array.map (fun (c, p) -> t.num_polygons + c, p) t.circle_polygon
  | `Circle_circle ->
    Array.map (fun (a, b) -> t.num_polygons + a, t.num_polygons + b) t.circle_circle

let num_manifolds t =
  ( Array.length t.polygon_polygon
  , Array.length t.circle_polygon
  , Array.length t.circle_circle )

let pair_equal (a1, b1) (a2, b2) = Int.equal a1 a2 && Int.equal b1 b2

let equal a b =
  a.num_polygons = b.num_polygons
  && Array.equal pair_equal a.polygon_polygon b.polygon_polygon
  && Array.equal pair_equal a.circle_polygon b.circle_polygon
  && Array.equal pair_equal a.circle_circle b.circle_circle

let pp ppf t =
  let rr, cr, cc = num_manifolds t in
  Format.fprintf ppf "rr=%d cr=%d cc=%d" rr cr cc
