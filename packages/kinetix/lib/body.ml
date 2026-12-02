(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t =
  { position : 'a
  ; rotation : 'a
  ; velocity : 'a
  ; angular_velocity : 'a
  ; inverse_mass : 'a
  ; inverse_inertia : 'a
  ; friction : 'a
  ; restitution : 'a
  ; collision_mode : 'd Nx.int32_t
  ; active : 'a
  ; n_vertices : 'd Nx.int32_t
  ; vertices : 'a
  ; radius : 'a
  }
[@@deriving ptree]

type ('s, 'd) b = ((float, 's, 'd) Nx.t, 'd) t
type ('a, 'd) desc = ('a, 'd) t

module Desc = struct
  type ('a, 'd) t = ('a, 'd) desc

  let walk = walk
end

let create dt ~num ~max_vertices =
  { position = Nx.zeros dt [| num; 2 |]
  ; rotation = Nx.zeros dt [| num |]
  ; velocity = Nx.zeros dt [| num; 2 |]
  ; angular_velocity = Nx.zeros dt [| num |]
  ; inverse_mass = Nx.zeros dt [| num |]
  ; inverse_inertia = Nx.zeros dt [| num |]
  ; friction = Nx.full dt [| num |] 1.
  ; restitution = Nx.zeros dt [| num |]
  ; collision_mode = Nx.full Nx.int32 [| num |] 1l
  ; active = Nx.zeros dt [| num |]
  ; n_vertices = Nx.zeros Nx.int32 [| num |]
  ; vertices = Nx.zeros dt [| num; max_vertices; 2 |]
  ; radius = Nx.zeros dt [| num |]
  }

let cast dt (t : ('s, 'd) b) =
  { position = Nx.cast dt t.position
  ; rotation = Nx.cast dt t.rotation
  ; velocity = Nx.cast dt t.velocity
  ; angular_velocity = Nx.cast dt t.angular_velocity
  ; inverse_mass = Nx.cast dt t.inverse_mass
  ; inverse_inertia = Nx.cast dt t.inverse_inertia
  ; friction = Nx.cast dt t.friction
  ; restitution = Nx.cast dt t.restitution
  ; collision_mode = t.collision_mode
  ; active = Nx.cast dt t.active
  ; n_vertices = t.n_vertices
  ; vertices = Nx.cast dt t.vertices
  ; radius = Nx.cast dt t.radius
  }

let place : type s e dev. e Nx.Placement.t -> (s, dev) b -> (s, e) b =
  fun p x -> Nx.Ptree.place (module Desc) p x

let num_slots (t : ('s, 'd) b) = (Nx.shape t.rotation).(0)

let num_active (t : ('s, Nx.host) b) =
  Array.fold_left
    (fun a (x : int32) -> if x <> 0l then a + 1 else a)
    0
    (Nx.to_array (Nx.cast Nx.int32 t.active))

let world_vertices t =
  let rotated = Vec2.rot t.rotation t.vertices in
  (* [position] holds one 2-vector per slot and the vertex axis sits between the
     slot axis and the component axis, so the translation gains axis [-2]. *)
  Nx.add rotated (Nx.unsqueeze ~axes:[ -2 ] t.position)

(* Unit-density geometry, from the note's §1.4. [triangle_area] and
   [edge_moment] keep whatever axes their arguments have in front of the
   component axis, so that one formula serves a single triangle on the host and
   a whole slot axis at once. *)

let triangle_area a b c =
  let edge = Nx.sub b a in
  let width = Vec2.norm edge in
  let along = Vec2.normalize edge in
  let reach = Nx.sum ~axes:[ -1 ] (Nx.mul (Nx.sub c a) along) in
  let foot = Nx.add a (Nx.mul (Nx.unsqueeze ~axes:[ -1 ] reach) along) in
  Nx.mul_s (Nx.mul width (Vec2.norm (Nx.sub c foot))) 0.5

let edge_moment p1 p2 =
  let axis_moment a b = Nx.add (Nx.square a) (Nx.add (Nx.mul b a) (Nx.square b)) in
  let spread =
    Nx.add (axis_moment (Vec2.x p1) (Vec2.x p2)) (axis_moment (Vec2.y p1) (Vec2.y p2))
  in
  (* The reference takes [p1] as the edge's second vertex and [p2] as its first
     (see the note); the moment is symmetric, so only the sign of the cross
     product carries the swap, and the absolute value drops it. *)
  Nx.abs (Nx.mul (Nx.div_s (Nx.mul_s (Vec2.cross p1 p2) 0.25) 3.) spread)

let mass_properties dt ~n_vertices ~vertices =
  if n_vertices < 3
  then None
  else if not (Array.for_all Float.is_finite vertices)
  then None
  else (
    let v = Nx.create dt [| n_vertices; 2 |] vertices in
    let fan = n_vertices - 2 in
    let first = Nx.broadcast_to [| fan; 2 |] (Nx.get [ 0 ] v) in
    let second = Nx.slice [ Nx.R (1, n_vertices - 1); Nx.A ] v in
    let third = Nx.slice [ Nx.R (2, n_vertices); Nx.A ] v in
    let area = Nx.item [] (Nx.sum ~axes:[ 0 ] (triangle_area first second third)) in
    if Float.equal area 0.
    then None
    else (
      let corner i = if i < n_vertices then Nx.get [ i ] v else Nx.zeros dt [| 2 |] in
      (* The reference's inertia table has four edges whatever the vertex count
         and masks by that count, so a triangle drops its closing edge [v2 -> v0] and keeps the edge into the zero padding instead. Reproduce it:
         it makes a triangle's inertia too small. *)
      let inertia =
        List.fold_left
          (fun total i ->
             if i >= n_vertices
             then total
             else Nx.add total (edge_moment (corner ((i + 1) mod 4)) (corner i)))
          (Nx.zeros dt [||])
          [ 0; 1; 2; 3 ]
      in
      let centroid = Nx.mean ~axes:[ 0 ] v in
      Some (area, Nx.item [ 0 ] centroid, Nx.item [ 1 ] centroid, Nx.item [] inertia)))

let pi = Float.pi

let recompute_mass t ~density ~n_vertices =
  let dt = Nx.dtype t.vertices in
  let beside = Nx.beside t.vertices in
  let max_vertices = (Nx.shape t.vertices).(1) in
  let is_polygon = Nx.greater_equal_s n_vertices 3. in
  (* [n;max_vertices]: which of a slot's vertex slots hold a real vertex, and
     which of the fan's triangles the reference keeps. *)
  let vertex_id =
    Nx.unsqueeze ~axes:[ 0 ] (Nx.arange_f_at beside dt 0. (float_of_int max_vertices) 1.)
  in
  let below bound = Nx.less vertex_id (Nx.unsqueeze ~axes:[ 1 ] bound) in
  let real_vertex = below n_vertices in
  let fan_triangle = below (Nx.sub_s n_vertices 2.) in
  (* The fan from vertex 0. A position past the vertex axis reads zero, which
     only the triangles [fan_triangle] drops ever reach. *)
  let index = Nx.arange_at beside Nx.int64 0 max_vertices 1 in
  let first = Nx.take ~axis:1 (Nx.zeros_like index) t.vertices in
  let second = Nx.take ~axis:1 (Nx.add_s index 1L) t.vertices in
  let third = Nx.take ~axis:1 (Nx.add_s index 2L) t.vertices in
  let triangle = triangle_area first second third in
  let area =
    Nx.sum ~axes:[ 1 ] (Nx.where fan_triangle triangle (Nx.zeros_like triangle))
  in
  (* The centroid offset is the mean of the real vertices. A circle has none, so
     its share is 0/0: drop it with a [where] before it reaches a position. *)
  let real = Vec2.indicator n_vertices real_vertex in
  let sum = Nx.sum ~axes:[ 1 ] (Nx.mul t.vertices (Nx.unsqueeze ~axes:[ -1 ] real)) in
  let com = Nx.div sum (Nx.unsqueeze ~axes:[ -1 ] (Vec2.zero_to_one n_vertices)) in
  let com = Nx.where (Nx.unsqueeze ~axes:[ -1 ] is_polygon) com (Nx.zeros_like com) in
  (* The pre-existing inverse mass decides whether a body moves at all: a
     fixated one keeps its pose and its zero inverse. *)
  let mobile = Vec2.indicator n_vertices (Nx.not_equal_s t.inverse_mass 0.) in
  let keeps_inertia = Vec2.indicator n_vertices (Nx.not_equal_s t.inverse_inertia 0.) in
  let com = Nx.mul com (Nx.unsqueeze ~axes:[ -1 ] mobile) in
  let position = Nx.add t.position com in
  let vertices = Nx.sub t.vertices (Nx.unsqueeze ~axes:[ 1 ] com) in
  (* The moment is taken about the centroid, so from the moved vertices. *)
  let quad_corner = Nx.take ~axis:1 (Nx.arange_at beside Nx.int64 0 4 1) vertices in
  let quad_vertex =
    let quad_id = Nx.unsqueeze ~axes:[ 0 ] (Nx.arange_f_at beside dt 0. 4. 1.) in
    Nx.less quad_id (Nx.unsqueeze ~axes:[ 1 ] n_vertices)
  in
  let moment = edge_moment (Nx.roll ~axis:1 (-1) quad_corner) quad_corner in
  let moment = Nx.mul moment (Nx.unsqueeze ~axes:[ -1 ] density) in
  let inertia = Nx.sum ~axes:[ 1 ] (Nx.where quad_vertex moment (Nx.zeros_like moment)) in
  let radius2 = Nx.square t.radius in
  let circle_mass = Nx.mul (Nx.mul_s radius2 pi) density in
  let circle_inertia =
    Nx.div_s (Nx.mul (Nx.mul_s (Nx.pow_s t.radius 4.) pi) density) 4.
  in
  let inverse x = Nx.div (Nx.ones_like x) (Vec2.zero_to_one x) in
  let inverse_mass =
    Nx.where
      is_polygon
      (Nx.mul (inverse (Nx.mul area density)) mobile)
      (Nx.mul (inverse circle_mass) mobile)
  in
  (* The reference gates the circle's *inertia* on the old inverse mass too;
     copying the asymmetry is deliberate. *)
  let inverse_inertia =
    Nx.where
      is_polygon
      (Nx.mul (inverse inertia) keeps_inertia)
      (Nx.mul (inverse circle_inertia) mobile)
  in
  { t with position; vertices; inverse_mass; inverse_inertia }
