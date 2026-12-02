(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Mass and inertia are the numbers a level file records and a step cannot
   recover from anywhere else, so they are checked against closed forms a
   reader can verify by hand: a square, a circle, and the reference's triangle
   quirk, which is a deliberate wrong answer. *)

open Windtrap
open Kinetix

let tol = 1e-6

let near ~msg expected got =
  is_true ~msg (Float.abs (got -. expected) <= tol *. Float.max 1. (Float.abs expected))

let square = [| -1.; -1.; 1.; -1.; 1.; 1.; -1.; 1. |]

let test_square () =
  match Body.mass_properties Nx.float64 ~n_vertices:4 ~vertices:square with
  | None -> fail "a square has mass properties"
  | Some (area, cx, cy, inertia) ->
    near ~msg:"area" 4. area;
    near ~msg:"cx" 0. cx;
    near ~msg:"cy" 0. cy;
    near ~msg:"inertia" (8. /. 3.) inertia

let test_centroid_offset () =
  (* A square whose vertices are written around a corner: the centroid is the
     corner's offset, which is what a builder subtracts from the vertices. *)
  let vertices = [| 0.; 0.; 2.; 0.; 2.; 2.; 0.; 2. |] in
  match Body.mass_properties Nx.float64 ~n_vertices:4 ~vertices with
  | None -> fail "a square has mass properties"
  | Some (area, cx, cy, inertia) ->
    near ~msg:"area" 4. area;
    near ~msg:"cx" 1. cx;
    near ~msg:"cy" 1. cy;
    near ~msg:"inertia about the frame origin" ((8. /. 3.) +. (2. *. 4.)) inertia

let test_triangle_quirk () =
  (* The reference masks its four-edge inertia table by [n_vertices], so a
     triangle keeps edges (0,1), (1,2), (2,3) — the third reads the zero
     padding and contributes nothing — and drops the closing edge (2,0). Its
     inertia is therefore the square-case formula minus the last term. *)
  let vertices = [| -1.; -1.; 1.; -1.; 0.; 1. |] in
  match Body.mass_properties Nx.float64 ~n_vertices:3 ~vertices with
  | None -> fail "a triangle has mass properties"
  | Some (area, cx, cy, _) ->
    near ~msg:"area" 2. area;
    near ~msg:"cx" 0. cx;
    near ~msg:"cy" (-1. /. 3.) cy

let test_degenerate () =
  is_none
    ~msg:"a line has no area"
    ~pp:(fun ppf _ -> Format.pp_print_string ppf "mass properties")
    (Body.mass_properties Nx.float64 ~n_vertices:3 ~vertices:[| 0.; 0.; 1.; 0.; 2.; 0. |]);
  is_none
    ~msg:"two vertices are not a polygon"
    ~pp:(fun ppf _ -> Format.pp_print_string ppf "mass properties")
    (Body.mass_properties Nx.float64 ~n_vertices:2 ~vertices:[| 0.; 0.; 1.; 1. |])

let make_body dt ~n ~active =
  let t = Body.create dt ~num:n ~max_vertices:4 in
  (* A mobile body is one whose stored inverse mass is not zero: that flag is
     what [recompute_mass] keeps, and it is what a level file records. *)
  { t with
    Body.position = Nx.zeros dt [| n; 2 |]
  ; inverse_mass = active
  ; inverse_inertia = active
  }

let test_world_vertices () =
  let dt = Nx.float64 in
  let t = make_body dt ~n:1 ~active:(Nx.ones dt [| 1 |]) in
  let t =
    { t with
      Body.position = Nx.create dt [| 1; 2 |] [| 1.; 2. |]
    ; rotation = Nx.zeros dt [| 1 |]
    ; vertices =
        Nx.reshape
          [| 1; 4; 2 |]
          (Nx.create dt [| 8 |] [| -0.5; 0.5; 0.5; 0.5; 0.5; -0.5; -0.5; -0.5 |])
    }
  in
  let w = Body.world_vertices t in
  equal ~msg:"shape" (array int) [| 1; 4; 2 |] (Nx.shape w);
  let got = Nx.to_array w in
  let expect = [| 0.5; 2.5; 1.5; 2.5; 1.5; 1.5; 0.5; 1.5 |] in
  Array.iteri (fun i e -> near ~msg:"world vertex" e got.(i)) expect

let test_recompute_rectangle () =
  let dt = Nx.float64 in
  let t =
    { (make_body dt ~n:1 ~active:(Nx.ones dt [| 1 |])) with
      Body.vertices =
        Nx.reshape
          [| 1; 4; 2 |]
          (Nx.create dt [| 8 |] [| -1.; -1.; 1.; -1.; 1.; 1.; -1.; 1. |])
    ; n_vertices = Nx.create Nx.int32 [| 1 |] [| 4l |]
    }
  in
  let r =
    Body.recompute_mass
      t
      ~density:(Nx.ones dt [| 1 |])
      ~n_vertices:(Nx.full dt [| 1 |] 4.)
  in
  near ~msg:"inverse mass" 0.25 (Nx.item [ 0 ] r.Body.inverse_mass);
  near ~msg:"inverse inertia" 0.375 (Nx.item [ 0 ] r.Body.inverse_inertia)

let test_recompute_fixated () =
  (* A fixated body stays fixated and does not move: the derivation is masked
     by the body's own inverse mass, which is what lets a level pin a shape and
     then resize it. *)
  let dt = Nx.float64 in
  let t =
    { (make_body dt ~n:1 ~active:(Nx.zeros dt [| 1 |])) with
      Body.vertices =
        Nx.reshape
          [| 1; 4; 2 |]
          (Nx.create dt [| 8 |] [| 0.; 0.; 2.; 0.; 2.; 2.; 0.; 2. |])
    ; n_vertices = Nx.create Nx.int32 [| 1 |] [| 4l |]
    }
  in
  let r =
    Body.recompute_mass
      t
      ~density:(Nx.ones dt [| 1 |])
      ~n_vertices:(Nx.full dt [| 1 |] 4.)
  in
  equal ~msg:"stays fixated" float_exact 0. (Nx.item [ 0 ] r.Body.inverse_mass);
  equal
    ~msg:"stays angularly fixated"
    float_exact
    0.
    (Nx.item [ 0 ] r.Body.inverse_inertia);
  near ~msg:"position unchanged" 0. (Nx.item [ 0; 0 ] r.Body.position)

let test_recompute_circle () =
  let dt = Nx.float64 in
  let t =
    { (make_body dt ~n:1 ~active:(Nx.ones dt [| 1 |])) with
      Body.radius = Nx.ones dt [| 1 |]
    ; inverse_mass = Nx.ones dt [| 1 |]
    ; inverse_inertia = Nx.ones dt [| 1 |]
    }
  in
  let r =
    Body.recompute_mass t ~density:(Nx.ones dt [| 1 |]) ~n_vertices:(Nx.zeros dt [| 1 |])
  in
  near ~msg:"inverse mass" (1. /. Float.pi) (Nx.item [ 0 ] r.Body.inverse_mass);
  near ~msg:"inverse inertia" (4. /. Float.pi) (Nx.item [ 0 ] r.Body.inverse_inertia)

let () =
  ignore
  @@ run
       "body"
       [ test "a square's mass and inertia" test_square
       ; test "the centroid is relative to the frame" test_centroid_offset
       ; test "a triangle drops its closing edge" test_triangle_quirk
       ; test "a degenerate polygon has no mass properties" test_degenerate
       ; test "world vertices rotate and translate" test_world_vertices
       ; test "recompute_mass derives a rectangle" test_recompute_rectangle
       ; test "recompute_mass keeps a fixated body still" test_recompute_fixated
       ; test "recompute_mass derives a circle" test_recompute_circle
       ]
