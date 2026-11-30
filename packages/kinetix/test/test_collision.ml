(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* M2's acceptance, which the physical-law tests of [test_step] cannot give: a
   table of pairs whose contact geometry is known in closed form, each checking
   normal, penetration and point to 1e-6, and the invariants that hold of every
   manifold however the shapes are posed.

   What the table pins down is the *convention*, because that is what a port
   loses silently: the normal points from the pair's first shape to its second,
   penetration is positive on overlap, and the point is where the note says it
   is — on the first circle's rim for a circle pair, on the polygon's boundary
   for a circle and a polygon, on the reference face for a polygon pair. The
   midpoint between two centres is the obvious guess for a contact point and it
   is the wrong one in all three.

   Every shape below is placed in the arena's interior, so the fixture's floor,
   walls and ceiling are candidate pairs that never become live lanes: the
   inactive half of the invariants is tested by them for free. *)

open Windtrap
open Kinetix

(* The geometry is capacity-independent, so the capacity is the one with room:
   [Spec.large] has eight free polygon slots past the fixture's four and four
   circles, which is what the pairs below need. *)
let spec = Spec.large
let physics = (Params.default Nx.float32).Params.physics
let pairing = Pairing.create spec

(* The world with its fixture; a shape added to it is slot 4 onwards. *)
let world () = Level.create Nx.float32 spec

type probe =
  { normal : float * float
  ; penetration : float
  ; point : float * float
  ; active : float
  }

(* One manifold slot of one lane, read as numbers. *)
let probe (m : ('s, 'd) Contact.Manifold.m) lane slot =
  let open Contact.Manifold in
  { normal = Nx.item [ lane; slot; 0 ] m.normal, Nx.item [ lane; slot; 1 ] m.normal
  ; penetration = Nx.item [ lane; slot ] m.penetration
  ; point = Nx.item [ lane; slot; 0 ] m.point, Nx.item [ lane; slot; 1 ] m.point
  ; active = Nx.item [ lane; slot ] m.active
  }

let lanes (m : ('s, 'd) Contact.Manifold.m) =
  let shape = Nx.shape m.Contact.Manifold.penetration in
  shape.(0), shape.(1)

(* The lane a pair occupies. The tables are the engine's own, so this is how a
   test names a contact without hard-coding an index that the ordering decides. *)
let lane_of ~what table (i, j) =
  match Array.find_index (fun (a, b) -> a = i && b = j) table with
  | Some k -> k
  | None -> failwith (Printf.sprintf "test_collision: %s has no pair (%d, %d)" what i j)

let near msg want got =
  is_true
    ~msg:(Printf.sprintf "%s: want %.7g, got %.7g" msg want got)
    (Float.abs (got -. want) <= 1e-6)

let near_point msg (wx, wy) (gx, gy) =
  near (msg ^ ": x") wx gx;
  near (msg ^ ": y") wy gy

let norm (x, y) = Float.hypot x y
let dot (ax, ay) (bx, by) = (ax *. bx) +. (ay *. by)
let cross (ax, ay) (bx, by) = (ax *. by) -. (ay *. bx)

(* {1 The table} *)

(* Two circles, centres 0.6 apart, radii 0.4 and 0.3: penetration 0.1 and the
   normal along the centre line. The point is on A's rim, which is the first
   circle's surface and not the midpoint. *)
let test_circle_circle () =
  let l = world () in
  let l, a, _ = Level.add_circle l ~position:(1.6, 2.) ~radius:0.4 () in
  let l, b, _ = Level.add_circle l ~position:(2.2, 2.) ~radius:0.3 () in
  let t = Collision.manifolds pairing l.Level.state in
  let m = t.State.contact.Contact.circle_circle in
  let p =
    probe m (lane_of ~what:"circle-circle" (Pairing.circle_circle pairing) (a, b)) 0
  in
  near "circle pair: active" 1. p.active;
  near_point "circle pair: the normal is the centre line" (1., 0.) p.normal;
  near "circle pair: penetration is r_a + r_b - d" 0.1 p.penetration;
  near_point "circle pair: the point is on a's rim" (2., 2.) p.point

(* The same contact with the slots the other way round. The pair is ordered by
   slot, so the whole geometry reflects: this is the direction check. *)
let test_circle_circle_reversed () =
  let l = world () in
  let l, a, _ = Level.add_circle l ~position:(2.2, 2.) ~radius:0.3 () in
  let l, b, _ = Level.add_circle l ~position:(1.6, 2.) ~radius:0.4 () in
  let t = Collision.manifolds pairing l.Level.state in
  let m = t.State.contact.Contact.circle_circle in
  let p =
    probe m (lane_of ~what:"circle-circle" (Pairing.circle_circle pairing) (a, b)) 0
  in
  near "reversed pair: active" 1. p.active;
  near_point "reversed pair: the normal points the other way" (-1., 0.) p.normal;
  near "reversed pair: penetration is unchanged" 0.1 p.penetration;
  near_point "reversed pair: the point is on the new a's rim" (1.9, 2.) p.point

(* A circle outside the corner of a box, near enough to touch: the clamped
   closest point is the corner itself, so the point and the normal are the
   corner's, not the edge's. *)
let test_circle_in_a_corner () =
  let l = world () in
  let l, box, _ = Level.add_rectangle l ~position:(2.5, 2.5) ~dimensions:(1., 1.) () in
  let l, c, _ = Level.add_circle l ~position:(1.7, 1.6) ~radius:0.6 () in
  let t = Collision.manifolds pairing l.Level.state in
  let m = t.State.contact.Contact.circle_polygon in
  let p =
    probe m (lane_of ~what:"circle-polygon" (Pairing.circle_polygon pairing) (c, box)) 0
  in
  near "corner: active" 1. p.active;
  near "corner: penetration is r - |centre - corner|" 0.1 p.penetration;
  near_point "corner: the point is the corner" (2., 2.) p.point;
  near_point "corner: the normal runs from the circle to the corner" (0.6, 0.8) p.normal

(* Two unit squares whose edges overlap by 0.25: two manifolds, both active
   because both incident vertices are strictly inside, sharing the normal and
   the penetration and carrying the two ends of the clipped edge.

   The point is the **incident** vertex, not its projection onto the reference
   face: reference space clips the along-face coordinate and leaves the depth
   coordinate as it is, so the two points sit on B's bottom edge — inside A by
   the penetration — and not on A's top edge. That is the reference's choice,
   and the midpoint between the two faces is the third wrong guess this table
   rules out. *)
let test_rectangles () =
  let l = world () in
  let l, a, _ = Level.add_rectangle l ~position:(2., 2.) ~dimensions:(1., 1.) () in
  let l, b, _ = Level.add_rectangle l ~position:(2., 2.75) ~dimensions:(1., 1.) () in
  let t = Collision.manifolds pairing l.Level.state in
  let m = t.State.contact.Contact.polygon_polygon in
  let lane = lane_of ~what:"polygon-polygon" (Pairing.polygon_polygon pairing) (a, b) in
  let first = probe m lane 0
  and second = probe m lane 1 in
  near "rectangles: slot 0 active" 1. first.active;
  near "rectangles: slot 1 active" 1. second.active;
  near_point "rectangles: slot 0 normal is +y" (0., 1.) first.normal;
  near_point "rectangles: slot 1 shares the normal" (0., 1.) second.normal;
  near "rectangles: slot 0 penetration is the overlap" 0.25 first.penetration;
  near "rectangles: slot 1 shares the penetration" 0.25 second.penetration;
  (* Both points are on B's bottom edge, and the two depths are equal, so which
     end is [cp1] is the argsort's tie-break and not a property to pin. *)
  let ends = [ fst first.point, snd first.point; fst second.point, snd second.point ] in
  List.iter (fun (_, y) -> near "rectangles: the point is on b's bottom edge" 2.25 y) ends;
  let xs = List.sort Float.compare (List.map fst ends) in
  near "rectangles: one point at the left end" 1.5 (List.nth xs 0);
  near "rectangles: one point at the right end" 2.5 (List.nth xs 1)

(* A square rotated by 0.2 rad resting on a square: the reference face is A's
   top edge, the incident face is B's lower edge, and the depths differ, so the
   deeper vertex is [cp1] and the point keeps its own x. *)
let test_rotated_rectangle () =
  let l = world () in
  let l, a, _ = Level.add_rectangle l ~position:(2.5, 2.) ~dimensions:(1., 1.) () in
  let angle = 0.2
  and half = 0.3 in
  let l, b, _ =
    Level.add_rectangle l ~position:(2.5, 2.35) ~dimensions:(0.6, 0.6) ~rotation:angle ()
  in
  let t = Collision.manifolds pairing l.Level.state in
  let m = t.State.contact.Contact.polygon_polygon in
  let lane = lane_of ~what:"polygon-polygon" (Pairing.polygon_polygon pairing) (a, b) in
  let first = probe m lane 0
  and second = probe m lane 1 in
  let c = Float.cos angle
  and s = Float.sin angle in
  (* B's four corners in the world: its local corners rotated, plus its
     position. The two deepest against A's top face are the two lowest, and
     [cp1] is the deeper of those. *)
  let corner (x, y) = 2.5 +. ((x *. c) -. (y *. s)), 2.35 +. ((x *. s) +. (y *. c)) in
  let corners =
    List.map corner [ -.half, half; half, half; half, -.half; -.half, -.half ]
  in
  let by_depth = List.sort (fun (_, y1) (_, y2) -> Float.compare y1 y2) corners in
  let deeper = List.nth by_depth 0
  and other = List.nth by_depth 1 in
  let penetration = 2.5 -. snd deeper in
  near "rotated: slot 0 active" 1. first.active;
  near "rotated: slot 1 active" 1. second.active;
  near_point "rotated: the normal is +y" (0., 1.) first.normal;
  near_point "rotated: slot 1 shares the normal" (0., 1.) second.normal;
  near "rotated: penetration is the deeper corner's depth" penetration first.penetration;
  near "rotated: slot 1 shares the penetration" penetration second.penetration;
  (* [cp1] is the deeper of the two incident vertices and the point is that
     vertex itself: see the note on the rectangle case above. *)
  near_point "rotated: cp1 is the deeper corner" deeper first.point;
  near_point "rotated: cp2 is the other corner" other second.point

(* A triangle on a rectangle. The fourth vertex slot is zero, which in a body's
   local frame is the centroid and therefore *inside* the triangle: unmasked,
   the polygon would be a quad with a sliver cut out of it, and the penetration
   would be larger than the overlap. That is what the mask is for, and asserting
   the exact penetration is what makes the mask observable. *)
let test_triangle () =
  let l = world () in
  let l, a, _ = Level.add_rectangle l ~position:(2.5, 1.) ~dimensions:(2., 1.) () in
  let third = 2. /. 3. in
  let vertices = [| 0., 4. /. 3.; 1., -.third; -1., -.third |] in
  let l, b, _ = Level.add_polygon l ~position:(2.5, 1.5 -. 0.1 +. third) ~vertices () in
  let t = Collision.manifolds pairing l.Level.state in
  let m = t.State.contact.Contact.polygon_polygon in
  let lane = lane_of ~what:"polygon-polygon" (Pairing.polygon_polygon pairing) (a, b) in
  let p = probe m lane 0 in
  near "triangle: active" 1. p.active;
  near_point "triangle: the normal is +y" (0., 1.) p.normal;
  near
    "triangle: penetration is the overlap, with the fourth slot masked"
    0.1
    p.penetration

(* {1 Invariants over poses} *)

(* A host LCG: the poses are arbitrary but a failure reproduces. *)
let scramble =
  let state = ref 20260 in
  fun () ->
    state := ((1103515245 * !state) + 12345) land 0x3FFFFFFF;
    Float.of_int !state /. Float.of_int 0x3FFFFFFF

let between lo hi = lo +. ((hi -. lo) *. scramble ())
let position () = between 0.4 4.6, between 0.4 4.6

let random_world () =
  let l = world () in
  let l =
    List.fold_left
      (fun l _ ->
         let l, _, _ =
           Level.add_circle
             l
             ~position:(position ())
             ~radius:(between 0.15 0.45)
             ~rotation:(between 0. 6.28)
             ()
         in
         l)
      l
      (List.init 3 Fun.id)
  in
  List.fold_left
    (fun l _ ->
       let l, _, _ =
         Level.add_rectangle
           l
           ~position:(position ())
           ~dimensions:(between 0.2 0.8, between 0.2 0.8)
           ~rotation:(between 0. 6.28)
           ()
       in
       l)
    l
    (List.init 6 Fun.id)

(* Every slot of every pair type: an active one carries a unit normal and a
   positive penetration, an inactive one carries zeros in all seven fields,
   which is what stops the solver warm-starting a contact that has ended. *)
let check_slots ~what (m : ('s, 'd) Contact.Manifold.m) =
  let lanes, slots = lanes m in
  for lane = 0 to lanes - 1 do
    for slot = 0 to slots - 1 do
      let p = probe m lane slot in
      if p.active > 0.5
      then (
        near (what ^ ": active normal is a unit vector") 1. (norm p.normal);
        is_true
          ~msg:(Printf.sprintf "%s: penetration %g on an active slot" what p.penetration)
          (p.penetration > 0.))
      else (
        near (what ^ ": inactive normal") 0. (norm p.normal);
        near (what ^ ": inactive penetration") 0. p.penetration;
        near (what ^ ": inactive point") 0. (norm p.point))
    done
  done

let test_invariants () =
  let l = random_world () in
  let t = Collision.manifolds pairing l.Level.state in
  let contact = t.State.contact in
  check_slots ~what:"circle-circle" contact.Contact.circle_circle;
  check_slots ~what:"circle-polygon" contact.circle_polygon;
  check_slots ~what:"polygon-polygon" contact.polygon_polygon;
  (* A circle's contact point is on its rim and ahead of it, in the normal's
     direction: that is the "points from the first shape to the second" rule,
     stated in the one place where it has a closed form. *)
  let circles = t.State.circle in
  let radius = Nx.to_array circles.Body.radius in
  let centre = Nx.to_array circles.Body.position in
  let circle_at slot = centre.(slot * 2), centre.((slot * 2) + 1) in
  let m = contact.Contact.circle_circle in
  Array.iteri
    (fun lane (a, b) ->
       let p = probe m lane 0 in
       if p.active > 0.5
       then (
         let ax, ay = circle_at a
         and bx, by = circle_at b in
         near
           "circle-circle: the point is on a's rim"
           radius.(a)
           (norm (fst p.point -. ax, snd p.point -. ay));
         is_true
           ~msg:"circle-circle: the normal points from a to b"
           (dot p.normal (bx -. ax, by -. ay) > 0.)))
    (Pairing.circle_circle pairing);
  (* Circle-polygon: the normal is collinear with the vector from the circle's
     centre to the contact point — the point is on the polygon's boundary — and
     the reference's sign rule is that it points from the circle *into* the
     polygon when the circle is outside, and is flipped when the circle is
     wholly inside (where [penetration] is the radius, by definition). *)
  let pm = contact.Contact.circle_polygon in
  Array.iteri
    (fun lane (c, _) ->
       let p = probe pm lane 0 in
       if p.active > 0.5
       then (
         let cx, cy = circle_at c in
         let to_point = fst p.point -. cx, snd p.point -. cy in
         let size = norm to_point in
         is_true
           ~msg:"circle-polygon: the normal is collinear with the point"
           (Float.abs (cross p.normal to_point) <= 1e-6 *. Float.max 1. size);
         let facing = dot p.normal to_point >= 0. in
         let inside = Float.abs (p.penetration -. radius.(c)) <= 1e-6 in
         is_true
           ~msg:
             (Printf.sprintf
                "circle-polygon: the normal faces %s (penetration %.6g, radius %.6g)"
                (if inside then "the centre" else "the boundary")
                p.penetration
                radius.(c))
           (Bool.equal facing (not inside))))
    (Pairing.circle_polygon pairing)

(* {1 The masks} *)

(* The collision matrix is a data mask, not a missing table entry: the slot is
   still there, with its flag cleared and its fields zeroed. *)
let kill matrix i j =
  let n = (Nx.shape matrix).(0) in
  let a = Nx.to_array matrix in
  a.((i * n) + j) <- 0.;
  a.((j * n) + i) <- 0.;
  Nx.create Nx.float32 [| n; n |] a

let test_collision_matrix () =
  let l = world () in
  let l, a, ai = Level.add_circle l ~position:(2., 2.) ~radius:0.5 () in
  let l, b, bi = Level.add_circle l ~position:(2.4, 2.) ~radius:0.5 () in
  let lane = lane_of ~what:"circle-circle" (Pairing.circle_circle pairing) (a, b) in
  let state = l.Level.state in
  let touched = (Collision.manifolds pairing state).State.contact.Contact.circle_circle in
  near "matrix: the pair touches before the mask" 1. (probe touched lane 0).active;
  let masked =
    { state with State.collision_matrix = kill state.State.collision_matrix ai bi }
  in
  let t = (Collision.manifolds pairing masked).State.contact.Contact.circle_circle in
  near "matrix: a masked pair is inactive" 0. (probe t lane 0).active;
  near "matrix: and holds no normal" 0. (norm (probe t lane 0).normal)

(* The mode filter stated on its own, as its doc says a test can: mode 0 is
   inert (only a 2 answers), 1 is normal, 2 collides with everything. *)
let test_modes () =
  let table =
    [ 0., 0., 0.; 0., 1., 0.; 0., 2., 1.; 1., 1., 1.; 1., 2., 1.; 2., 2., 1. ]
  in
  List.iter
    (fun (a, b, want) ->
       let got =
         Nx.item
           []
           (Collision.should_collide (Nx.scalar Nx.float32 a) (Nx.scalar Nx.float32 b))
       in
       near (Printf.sprintf "modes %g x %g" a b) want got)
    table

let () =
  ignore
  @@ run
       "collision"
       [ test "a circle on a circle" test_circle_circle
       ; test "the same contact, reversed" test_circle_circle_reversed
       ; test "a circle in a corner" test_circle_in_a_corner
       ; test "two rectangles overlap by their penetration" test_rectangles
       ; test "a rotated rectangle on an axis-aligned one" test_rotated_rectangle
       ; test "a triangle is masked past its third vertex" test_triangle
       ; test "manifold invariants over arbitrary poses" test_invariants
       ; test "the collision matrix masks a pair" test_collision_matrix
       ; test "should_collide is the mode table" test_modes
       ]
