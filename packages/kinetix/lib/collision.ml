(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Mf = Contact.Manifold

type ('s, 'd) body = ('s, 'd) Body.b

(* A tensor of a state's floats, the payload of every quantity below. *)
type ('s, 'd) f = (float, 's, 'd) Nx.t

(* The reference's two sentinels and its tie-breaking epsilon, from note §3.3:
   the axis test starts at [-99999] and only a strictly greater separation
   takes over, a clipped depth is bounded by the same number, and a polygon
   pair whose separations differ by less than [0.01] keeps [a] as the reference
   face so that the contact point does not flip between steps. *)
let sep_floor = -99999.
let clip_high = 999999.
let ref_eps = 0.01

let should_collide a b =
  let collide =
    Nx.logical_or
      (Nx.logical_or (Nx.equal_s a 2.) (Nx.equal_s b 2.))
      (Nx.greater_s (Nx.mul a b) 0.)
  in
  Vec2.indicator a collide

(* [modes b] is a body's collision mode as floats: what [should_collide] reads,
   and the only reason a mode ever leaves int32. *)
let modes (b : ('s, 'd) body) = Nx.cast (Nx.dtype b.Body.position) b.Body.collision_mode

(* [live b] is a body's active flag as a mask; a state stores flags as 0/1
   floats so that they survive a [cast]. [collide a b] is the mode filter. *)
let live (b : ('s, 'd) body) = Nx.greater_s b.Body.active 0.5
let collide a b = Nx.greater_s (should_collide (modes a) (modes b)) 0.5
let dot u v = Nx.sum ~axes:[ -1 ] (Nx.mul u v)

(* The two reductions [last_entry] takes, spelled without the optional labels
   so that they can be passed as arguments. *)
let maximum_along ~axes x = Nx.max ~axes x
let minimum_along ~axes x = Nx.min ~axes x

(* A per-pair scalar as [n;1], so that it stretches against a [n;2] vector and
   against a [n;V] per-vertex array alike. *)
let column x = Nx.unsqueeze ~axes:[ -1 ] x

(* A per-pair 2-vector as [n;1;2], so that it stretches against [n;V;2]. *)
let spread v = Nx.unsqueeze ~axes:[ -2 ] v

(* [rmat (pi / 2)], as the reference spells it. [Vec2] does not simplify the
   rotation and at float32 [cos (pi / 2)] is [-4.3711388e-08], not zero; the
   note keeps that epsilon so that a port stays bit-comparable. *)
let rot_left v =
  let angle = Nx.scalar_at (Nx.beside v) (Nx.dtype v) (Float.pi /. 2.) in
  Vec2.rot angle v

let is_triangle (n_vertices : 'd Nx.int32_t) = Nx.equal_s n_vertices 3l

(* [pick_vertex i v] is vertex [i] of every pair: [i] is [n], [v] is [n;V;2]
   and the result [n;2]. A position the pair does not have reads zero, which is
   what the axis test's sentinel index [-1] gives here. *)
let pick_vertex (i : 'd Nx.int64_t) (v : ('v, 's, 'd) Nx.t) =
  let n = (Nx.shape i).(0) in
  let at = Nx.broadcast_to [| n; 1; 2 |] (Nx.unsqueeze ~axes:[ 1; 2 ] i) in
  Nx.squeeze ~axes:[ 1 ] (Nx.take_along_axis ~axis:1 at v)

(* [pick_two i v] is both vertices [i] of every pair: [i] is [n;2], [v] is
   [n;V;2] and the result [n;2;2]. *)
let pick_two (i : 'd Nx.int64_t) (v : ('v, 's, 'd) Nx.t) =
  let n = (Nx.shape i).(0) in
  Nx.take_along_axis ~axis:1 (Nx.broadcast_to [| n; 2; 2 |] (column i)) v

(* [dot_pairs u v] is [dot u_i v_j] over every pair of axes: [u] and [v] are
   [n;V;2], the result [n;V;V]. *)
let dot_pairs u v =
  Nx.sum ~axes:[ -1 ] (Nx.mul (Nx.unsqueeze ~axes:[ 2 ] u) (Nx.unsqueeze ~axes:[ 1 ] v))

(* [last_entry ~reduce ~shift ~mask x] replaces the last entry of every row of
   [x] along its last axis with [reduce] of the others, shifted, where [mask]
   holds. [x] is [n;V] — one row per pair — or [n;A;V], one row per axis. It is
   the reference's augmented entry: a triangle's fourth vertex is pushed out of
   a [min] or a [max] instead of being read as a zero. *)
let last_entry ~reduce ~shift ~mask x =
  let rank = Nx.ndim x in
  let lead = List.init (rank - 1) (fun _ -> Nx.A) in
  let count = (Nx.shape x).(rank - 1) in
  let head = Nx.slice (lead @ [ Nx.R (0, count - 1) ]) x in
  let current = Nx.slice (lead @ [ Nx.I (count - 1) ]) x in
  let value = Nx.add_s (reduce ~axes:[ -1 ] head) shift in
  let mask =
    if Int.equal rank 2
    then mask
    else Nx.unsqueeze ~axes:(List.init (rank - 2) (fun i -> i + 1)) mask
  in
  Nx.concatenate ~axis:(rank - 1) [ head; column (Nx.where mask value current) ]

(* [next_vertices ~n_vertices v] is [v] shifted by one along its vertex axis,
   with the reference's fix-up: entry [n_vertices - 1] becomes [v]'s first
   vertex, so a triangle's fourth edge repeats its first vertex and every
   polygon test masks it. *)
let next_vertices (v : ('s, 'd) f) ~(n_vertices : 'd Nx.int32_t) =
  let count = (Nx.shape v).(1) in
  let order =
    Nx.place
      (Nx.beside v)
      (Nx.init Nx.int64 [| count |] (fun i -> Int64.of_int ((i.(0) + 1) mod count)))
  in
  let shifted =
    Nx.take_along_axis
      ~axis:1
      (Nx.broadcast_to (Nx.shape v) (Nx.reshape [| 1; count; 1 |] order))
      v
  in
  let fix =
    Nx.equal
      (Nx.reshape [| 1; count; 1 |] (Nx.arange_at (Nx.beside v) Nx.int64 0 count 1))
      (Nx.unsqueeze ~axes:[ 1; 2 ] (Nx.sub_s (Nx.cast Nx.int64 n_vertices) 1L))
  in
  Nx.where fix (spread (Nx.slice [ Nx.A; Nx.I 0 ] v)) shifted

(* [edge_normals ~n_vertices v] is the outward normal of every edge of a
   polygon in its own frame: [rot_left] of the edge, divided by its length —
   the reference rotates first and divides second. The winding is clockwise,
   so these point out of the polygon. *)
let edge_normals (v : ('s, 'd) f) ~(n_vertices : 'd Nx.int32_t) =
  let edge = Nx.sub (next_vertices v ~n_vertices) v in
  let length = Vec2.zero_to_one (Vec2.norm edge) in
  Nx.div (rot_left edge) (column length)

(* [next_index i n] is the vertex after [i] around a polygon of [n] vertices,
   the reference's [(i + 1) % n]. An axis test that found no axis leaves
   [i = -1] and lands on vertex 0 here, as it does in Python. *)
let next_index (i : 'd Nx.int64_t) (n_vertices : 'd Nx.int32_t) =
  Nx.mod_ (Nx.add_s i 1L) (Nx.cast Nx.int64 n_vertices)

(* [restitution_target a b point normal] is the reference's [v_rest]: the
   normal velocity of the pair at [point], positive when separating, times the
   smaller of the two restitutions. It is measured on the velocities the pair
   has now — gravity, the motors and the thrusters of this step are already in
   them — which is why a restitution of one adds energy. *)
let restitution_target (a : ('s, 'd) body) b point normal =
  let point_a =
    Nx.add
      a.Body.velocity
      (Vec2.sv_cross a.Body.angular_velocity (Nx.sub point a.Body.position))
  in
  let point_b =
    Nx.add
      b.Body.velocity
      (Vec2.sv_cross b.Body.angular_velocity (Nx.sub point b.Body.position))
  in
  Nx.mul
    (Nx.minimum a.Body.restitution b.Body.restitution)
    (dot (Nx.sub point_b point_a) normal)

(* [zero_inactive m] is the reference's [select(active, value, 0)] over a whole
   manifold: an inactive slot holds zeros in every field, its carried impulses
   included, or the solver would warm-start a contact that ended. *)
let zero_inactive (m : ('s, 'd) Mf.m) =
  let kept = Nx.greater_s m.Mf.active 0.5 in
  let keep x = Nx.where kept x (Nx.zeros_like x) in
  (* A vector field has one axis more than its flag, and the mask needs the
     same rank or the alignment of the two would be wrong. *)
  let keep_vector x = Nx.where (column kept) x (Nx.zeros_like x) in
  { Mf.normal = keep_vector m.Mf.normal
  ; penetration = keep m.Mf.penetration
  ; point = keep_vector m.Mf.point
  ; active = keep m.Mf.active
  ; acc_normal = keep m.Mf.acc_normal
  ; acc_tangent = keep m.Mf.acc_tangent
  ; restitution_target = keep m.Mf.restitution_target
  }

(* [one_slot ~flag ~normal ~penetration ~point ~target ~prev] is the manifold
   of a pair type that carries one contact point: the per-pair fields gain the
   slot axis of one, and the impulses of the previous slot survive only where
   both it and this slot are active. *)
let one_slot ~flag ~normal ~penetration ~point ~target ~prev =
  let carried = Nx.mul prev.Mf.active (column flag) in
  { Mf.normal = spread normal
  ; penetration = column penetration
  ; point = spread point
  ; active = column flag
  ; acc_normal = Nx.mul prev.Mf.acc_normal carried
  ; acc_tangent = Nx.mul prev.Mf.acc_tangent carried
  ; restitution_target = column target
  }

let circle_circle (a : ('s, 'd) body) (b : ('s, 'd) body) (prev : ('s, 'd) Mf.m) =
  let offset = Nx.sub b.Body.position a.Body.position in
  let distance = Vec2.norm offset in
  let radius = Nx.add a.Body.radius b.Body.radius in
  let active =
    Nx.logical_and
      (Nx.less distance radius)
      (Nx.logical_and (live a) (Nx.logical_and (live b) (collide a b)))
  in
  let flag = Vec2.indicator distance active in
  let normal = Vec2.normalize offset in
  let point = Nx.add a.Body.position (Nx.mul normal (column a.Body.radius)) in
  let penetration = Nx.sub radius distance in
  let target = restitution_target a b point normal in
  zero_inactive (one_slot ~flag ~normal ~penetration ~point ~target ~prev)

let circle_polygon (a : ('s, 'd) body) (b : ('s, 'd) body) (prev : ('s, 'd) Mf.m) =
  let rotation = b.Body.rotation in
  let verts = b.Body.vertices in
  let count = (Nx.shape verts).(1) in
  let local = Vec2.rot_t rotation (Nx.sub a.Body.position b.Body.position) in
  let edge = Nx.sub (next_vertices verts ~n_vertices:b.Body.n_vertices) verts in
  let length = Vec2.norm edge in
  let along = Nx.div edge (column (Vec2.zero_to_one length)) in
  let from_vertex = Nx.sub (spread local) verts in
  let side = Vec2.cross edge from_vertex in
  let projection = dot along from_vertex in
  let reach = Nx.minimum (Nx.maximum_s projection 0.) length in
  let clipped = Nx.add verts (Nx.mul along (column reach)) in
  let dists = Vec2.norm (Nx.sub clipped (spread local)) in
  let triangle = is_triangle b.Body.n_vertices in
  let ranked = last_entry ~reduce:maximum_along ~shift:1. ~mask:triangle dists in
  let closest = pick_vertex (Nx.argmin ~axis:1 ranked) clipped in
  let inner = Nx.less_s side 0. in
  let inside =
    Nx.logical_and
      (Nx.all ~axes:[ 1 ] (Nx.slice [ Nx.A; Nx.R (0, count - 1) ] inner))
      (Nx.logical_or (Nx.slice [ Nx.A; Nx.I (count - 1) ] inner) triangle)
  in
  let radius = a.Body.radius in
  let to_centre = Nx.sub local closest in
  let depth = Vec2.norm to_centre in
  let touch = Nx.logical_or (Nx.less_equal depth radius) inside in
  let active =
    Nx.logical_and touch (Nx.logical_and (live a) (Nx.logical_and (live b) (collide a b)))
  in
  let flag = Vec2.indicator depth active in
  (* From the circle's centre towards the boundary outside, the normal points
     from the circle into the polygon; inside, the reference flips the offset
     before negating, so the normal points out of the polygon. *)
  let direction = Nx.where (column inside) (Nx.neg to_centre) to_centre in
  let normal = Nx.neg (Vec2.normalize (Vec2.rot rotation direction)) in
  let point = Nx.add (Vec2.rot rotation closest) b.Body.position in
  let penetration = Nx.where inside radius (Nx.sub radius depth) in
  let target = restitution_target a b point normal in
  zero_inactive (one_slot ~flag ~normal ~penetration ~point ~target ~prev)

(* The per-body quantities a polygon-polygon test reads, computed once and used
   by both directions of the axis test. *)
type ('s, 'd) frame =
  { world : ('s, 'd) f (* [n;V;2]: the vertices in world coordinates *)
  ; local : ('s, 'd) f (* [n;V;2]: in the polygon's own frame *)
  ; normals : ('s, 'd) f (* [n;V;2]: one outward normal per edge *)
  ; position : ('s, 'd) f (* [n;2] *)
  ; rotation : ('s, 'd) f (* [n] *)
  ; n_vertices : 'd Nx.int32_t
  }

let frame (b : ('s, 'd) body) =
  { world =
      Nx.add (Vec2.rot (column b.Body.rotation) b.Body.vertices) (spread b.Body.position)
  ; local = b.Body.vertices
  ; normals = edge_normals b.Body.vertices ~n_vertices:b.Body.n_vertices
  ; position = b.Body.position
  ; rotation = b.Body.rotation
  ; n_vertices = b.Body.n_vertices
  }

(* [sat a b] tests the faces of [a] against the vertices of [b]: the largest
   separation over [a]'s four axes, the index of the axis that gives it ([-1]
   when none does, which is what a degenerate polygon leaves) and the two [b]
   vertices deepest inside that half-plane, in [b]'s world coordinates. *)
let sat (a : ('s, 'd) frame) (b : ('s, 'd) frame) =
  let in_a = Vec2.rot_t (column a.rotation) (Nx.sub b.world (spread a.position)) in
  let against = dot_pairs a.normals in_a in
  let own = dot_pairs a.normals a.local in
  let own =
    last_entry ~reduce:minimum_along ~shift:(-1.) ~mask:(is_triangle a.n_vertices) own
  in
  let against =
    last_entry ~reduce:maximum_along ~shift:1. ~mask:(is_triangle b.n_vertices) against
  in
  let separation = Nx.sub (Nx.min ~axes:[ -1 ] against) (Nx.max ~axes:[ -1 ] own) in
  let axes = (Nx.shape separation).(1) in
  let number =
    Nx.reshape
      [| 1; axes |]
      (Nx.arange_at (Nx.beside separation) (Nx.dtype separation) 0 axes 1)
  in
  (* The reference runs a running maximum from [-99999] and keeps the first axis
     that beats it strictly, which is an [argmax] over the axes a polygon has:
     a masked axis and a NaN separation never win. *)
  let eligible =
    Nx.logical_and
      (Nx.less number (column (Nx.cast (Nx.dtype separation) a.n_vertices)))
      (Nx.logical_and
         (Nx.logical_not (Nx.isnan separation))
         (Nx.greater_s separation sep_floor))
  in
  let ranked = Nx.where eligible separation (Nx.full_like separation sep_floor) in
  let best = Nx.max ~axes:[ 1 ] ranked in
  let found = Nx.any ~axes:[ 1 ] eligible in
  let deepest = Nx.argmax ~axis:1 ranked in
  let index = Nx.where found deepest (Nx.full_like deepest (-1L)) in
  let order = Nx.slice [ Nx.A; Nx.A; Nx.R (0, 2) ] (Nx.argsort ~axis:2 against) in
  best, index, pick_two (pick_vertex index order) b.world

let polygon_polygon (a : ('s, 'd) body) (b : ('s, 'd) body) (prev : ('s, 'd) Mf.m) =
  let frame_a = frame a
  and frame_b = frame b in
  let a_sep, a_idx, a_incident = sat frame_a frame_b in
  let b_sep, b_idx, b_incident = sat frame_b frame_a in
  let b_is_reference = Nx.less (Nx.add_s a_sep ref_eps) b_sep in
  let reference = column b_is_reference in
  let choose x y = Nx.where reference x y in
  let most_sep = Nx.maximum a_sep b_sep in
  let penetration = Nx.neg most_sep in
  let ref0 = choose (pick_vertex b_idx frame_b.world) (pick_vertex a_idx frame_a.world) in
  let ref1 =
    choose
      (pick_vertex (next_index b_idx frame_b.n_vertices) frame_b.world)
      (pick_vertex (next_index a_idx frame_a.n_vertices) frame_a.world)
  in
  let incident0 =
    choose (Nx.slice [ Nx.A; Nx.I 0 ] b_incident) (Nx.slice [ Nx.A; Nx.I 0 ] a_incident)
  in
  let incident1 =
    choose (Nx.slice [ Nx.A; Nx.I 1 ] b_incident) (Nx.slice [ Nx.A; Nx.I 1 ] a_incident)
  in
  (* The outward normal of the reference face, negated when the reference face
     belongs to [b], so that [normal] always points from [a] into [b]. *)
  let normal =
    choose
      (Nx.neg (Vec2.rot frame_b.rotation (pick_vertex b_idx frame_b.normals)))
      (Vec2.rot frame_a.rotation (pick_vertex a_idx frame_a.normals))
  in
  let active =
    Nx.logical_and
      (Nx.less_s most_sep 0.)
      (Nx.logical_and (live a) (Nx.logical_and (live b) (collide a b)))
  in
  (* Reference space: [rmat (pi + atan2 d.x d.y)] sends the reference face to
     the segment [{0} x [0; L]], so clipping is the incident face's y against
     [[0; L]] and its x is the depth it reaches. *)
  let d = Nx.sub ref0 ref1 in
  let length = Vec2.norm d in
  let dx = Vec2.x d
  and dy = Vec2.y d in
  (* Inactive and degenerate slots leave [d = (0, 0)], where [atan2]'s primal
     is zero and its derivative divides by [|d|² = 0]; sending the origin to
     [(0, 1)] keeps the zero angle and makes both forward and reverse mode
     finite. *)
  let dy_safe =
    Nx.where (Nx.logical_and (Nx.equal_s dx 0.) (Nx.equal_s dy 0.)) (Nx.ones_like dy) dy
  in
  let angle =
    Nx.add (Nx.scalar_at (Nx.beside d) (Nx.dtype d) Float.pi) (Nx.atan2 dx dy_safe)
  in
  let clipped =
    let project point = Vec2.rot angle (Nx.sub point ref0) in
    let in_ref = Nx.stack ~axis:1 [ project incident0; project incident1 ] in
    let depth = Vec2.clip ~lo:sep_floor ~hi:clip_high (Vec2.x in_ref) in
    let along = Nx.minimum (Nx.maximum_s (Vec2.y in_ref) 0.) (column length) in
    Vec2.of_xy depth along
  in
  let depth = Vec2.x clipped in
  let deeper = Nx.argmax ~axis:1 depth in
  let other = Nx.sub (Nx.ones_like deeper) deeper in
  let to_world point = Nx.add (Vec2.rot_t angle (pick_vertex point clipped)) ref0 in
  let first = to_world deeper
  and second = to_world other in
  let both_inside = Nx.greater_s (Nx.min ~axes:[ 1 ] depth) 0. in
  let live0 = Vec2.indicator most_sep active in
  let live1 = Nx.mul live0 (Vec2.indicator most_sep both_inside) in
  let slots = Nx.stack ~axis:1 [ live0; live1 ] in
  let carried = Nx.mul prev.Mf.active slots in
  zero_inactive
    { Mf.normal = Nx.stack ~axis:1 [ normal; normal ]
    ; penetration = Nx.stack ~axis:1 [ penetration; penetration ]
    ; point = Nx.stack ~axis:1 [ first; second ]
    ; active = slots
    ; acc_normal = Nx.mul prev.Mf.acc_normal carried
    ; acc_tangent = Nx.mul prev.Mf.acc_tangent carried
    ; restitution_target =
        Nx.stack
          ~axis:1
          [ restitution_target a b first normal; restitution_target a b second normal ]
    }

(* [index_of ~like pairs k] is the [k]th slot index of every pair of a host
   table, as a tensor: the table is structure, so under a trace this is a
   constant. *)
let index_of ~(like : ('s, 'd) f) pairs k =
  let at = Nx.beside like in
  Nx.place
    at
    (Nx.init
       Nx.int64
       [| Array.length pairs |]
       (fun i ->
          let a, b = pairs.(i.(0)) in
          Int64.of_int (if Int.equal k 0 then a else b)))

(* [matrix_allowed matrix ~rows ~cols] is the collision matrix read at each
   pair's unified shape indices: one gather of the flattened matrix, never a
   host read. *)
let matrix_allowed (matrix : ('s, 'd) f) ~rows ~cols =
  let side = (Nx.shape matrix).(0) in
  let flat = Nx.reshape [| side * side |] matrix in
  Nx.take ~axis:0 (Nx.add (Nx.mul_s rows (Int64.of_int side)) cols) flat

(* [gather bodies ~allowed i] is the pair's bodies: every field of [bodies] at
   the slot indices [i], with the collision matrix's flag folded into [active]
   so that the three tests apply the whole rule the interface states. *)
let gather (bodies : ('s, 'd) body) ~(allowed : ('s, 'd) f) (i : 'd Nx.int64_t) =
  let field x = Nx.take ~axis:0 i x in
  { Body.position = field bodies.Body.position
  ; rotation = field bodies.rotation
  ; velocity = field bodies.velocity
  ; angular_velocity = field bodies.angular_velocity
  ; inverse_mass = field bodies.inverse_mass
  ; inverse_inertia = field bodies.inverse_inertia
  ; friction = field bodies.friction
  ; restitution = field bodies.restitution
  ; collision_mode = field bodies.collision_mode
  ; active = Nx.mul (field bodies.active) allowed
  ; n_vertices = field bodies.n_vertices
  ; vertices = field bodies.vertices
  ; radius = field bodies.radius
  }

let manifolds (pairing : Pairing.t) (t : ('s, 'd) State.s) =
  let matrix = t.State.collision_matrix in
  let allowed kind =
    let pairs = Pairing.shape_indices pairing kind in
    matrix_allowed
      matrix
      ~rows:(index_of ~like:matrix pairs 0)
      ~cols:(index_of ~like:matrix pairs 1)
  in
  let polygons = t.State.polygon
  and circles = t.State.circle in
  let rr = Pairing.polygon_polygon pairing in
  let rr_allowed = allowed `Polygon_polygon in
  let rr_slots =
    polygon_polygon
      (gather polygons ~allowed:rr_allowed (index_of ~like:polygons.Body.position rr 0))
      (gather polygons ~allowed:rr_allowed (index_of ~like:polygons.Body.position rr 1))
      t.State.contact.Contact.polygon_polygon
  in
  let cr = Pairing.circle_polygon pairing in
  let cr_allowed = allowed `Circle_polygon in
  let cr_slots =
    circle_polygon
      (gather circles ~allowed:cr_allowed (index_of ~like:circles.Body.position cr 0))
      (gather polygons ~allowed:cr_allowed (index_of ~like:polygons.Body.position cr 1))
      t.State.contact.Contact.circle_polygon
  in
  let cc = Pairing.circle_circle pairing in
  let cc_allowed = allowed `Circle_circle in
  let cc_slots =
    circle_circle
      (gather circles ~allowed:cc_allowed (index_of ~like:circles.Body.position cc 0))
      (gather circles ~allowed:cc_allowed (index_of ~like:circles.Body.position cc 1))
      t.State.contact.Contact.circle_circle
  in
  { t with
    State.contact =
      { Contact.polygon_polygon = rr_slots
      ; circle_polygon = cr_slots
      ; circle_circle = cc_slots
      }
  }

let contacts _ (t : ('s, 'd) State.s) =
  let count (m : ('s, 'd) Mf.m) = Nx.sum m.Mf.active in
  Nx.add
    (count t.State.contact.Contact.polygon_polygon)
    (Nx.add
       (count t.State.contact.Contact.circle_polygon)
       (count t.State.contact.Contact.circle_circle))
