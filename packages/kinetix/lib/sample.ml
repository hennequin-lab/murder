(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type family =
  [ `Kinetic
  | `Locomotion
  ]

let pp_family ppf = function
  | `Kinetic -> Format.pp_print_string ppf "kinetic"
  | `Locomotion -> Format.pp_print_string ppf "locomotion"

type t =
  { spec : Spec.t
  ; family : family
  ; proposals : int
  ; floor_role_distribution : float array
  ; add_thruster_chance : float
  }

let create
      ?(proposals = 8)
      ?(floor_role_distribution = [| 0.75; 0.; 0.25; 0. |])
      ?(add_thruster_chance = 0.75)
      spec
      family
  =
  if spec.Spec.num_static_fixated < 4
  then
    invalid_arg
      (Printf.sprintf
         "kinetix: Sample.create: num_static_fixated is %d, a level needs four"
         spec.Spec.num_static_fixated);
  { spec; family; proposals; floor_role_distribution; add_thruster_chance }

let spec t = t.spec
let family t = t.family
let proposals t = t.proposals
let floor_role_distribution t = t.floor_role_distribution
let add_thruster_chance t = t.add_thruster_chance

let floor_extent spec =
  let w, h = spec.Spec.screen in
  let ppu = Float.of_int spec.Spec.pixels_per_unit in
  0., Float.of_int w /. ppu, 0., Float.of_int h /. ppu

(* -------------------------------------------------------------------------- *)
(* The distribution's numbers.

   These are the reference's [UEDParams] and the constants of
   [locomotion_distribution.py], as doc/notes/04-levels-eval.md §3.1.1, §3.3 and
   §3.8 list them. They decide what the distribution *is*, so they are named
   once and used nowhere else. *)

(* [UEDParams.max_shape_size], not {!Spec.max_shape_size}: both mutators pass
   the UED parameter explicitly, and it is 1.0 where the static environment's is
   2.0. *)
let ued_max_shape_size = 1.
let min_rect_half_size = 0.05
let min_circle_size = 0.1
let circle_size_coeff = 0.8
let large_rect_dim_chance = 0.3
let large_rect_dim_scale = 2.
let goal_body_opposite_side_chance = 0.5
let fixate_chance_min = 0.02
let fixate_chance_scale = 4.
let fixate_chance_max = 1.
let fixate_bottom_bias = 0.6
let connect_to_fixated_coeff = 0.05
let connect_visibility_min = 0.05
let connect_no_visibility_bias = 10.
let motor_on_chance = 0.8
let motor_min_speed = 0.4
let motor_max_speed = 3.
let motor_min_power = 1.
let motor_max_power = 3.
let wheel_max_power = 1.
let min_revolute_joints = 2
let joint_limit_chance = 0.4
let joint_limit_max = Float.pi
let thruster_power_multiplier = 2.
let thruster_align_com_chance = 0.8
let thruster_power_scale_min = 0.5
let thruster_power_scale_span = 1.5
let add_connected_shape_chance = 0.35
let add_shape_chance = 0.35
let add_no_shape_chance = 0.3

(* The floor's top edge in world units. [create_empty_sim] puts it twice its
   [floor_offset] above the bottom of the box, which is 0.4 whatever the scene
   size, and each mutator's "keep above the floor" term is that number. *)
let floor_top = 0.4

(* At this many shape slots the reference draws one proposal and never fixates:
   a small world has no room to be lucky. *)
let small_capacity_shapes = 7

(* The locomotion distribution (§3.8). *)
let locomotion_goal_radius = 0.3
let locomotion_goal_y = 1.
let locomotion_goal_x = 2.
let locomotion_goal_x_ratio = 0.9
let locomotion_ground_clearance = 0.1
let locomotion_wall_margin = 0.2
let locomotion_connection_gap = 0.05
let locomotion_motor_power = 3.
let locomotion_motor_limit = Float.pi /. 4.
let locomotion_leg_splay = Float.pi /. 8.
let locomotion_body_dimensions = 0.6, 0.2
let locomotion_leg_dimensions = 0.1, 0.3
let locomotion_ankle_dimensions = 0.1, 0.2
let locomotion_extra_legs = 1

(* -------------------------------------------------------------------------- *)
(* Keys and draws.

   A sampler is host code: a level is decided slot by slot and written with the
   host builders, so the sample is built at [Nx.host] and placed at the key's
   device once at the end.

   [fold_in] stands for the reference's [split]: draw [i] of a sample reads
   [fold_in root i], so a level is a function of the sampler's key alone. The
   reference splits a key per mutator ([split(_rng, 9)] and so on); a mutator
   here takes one key and folds its own draws out of it, which is the same idea
   one level down. The draws are {!Nx.Rng}'s primitives rather than Jax's, so the
   values agree in distribution and not bit for bit. *)

let level_dtype = Nx.float32

(* The caller's key is a pair of words and a host key is a seed. Folding both
   words in keeps two keys that came out of one [split] apart, which a
   first-word-only seed would not: a batch drawn from [split ~n:64] would
   otherwise collapse onto a single level. *)
let host_key key =
  let fold seed word = seed * 65599 lxor Int32.to_int word in
  Nx.Rng.key (Array.fold_left fold 0 (Nx.to_array (Nx.Rng.to_tensor key)))

type stream =
  { root : Nx.host Nx.Rng.key
  ; mutable step : int
  }

let stream root = { root; step = 0 }

let next_key s =
  let key = Nx.Rng.fold_in s.root s.step in
  s.step <- s.step + 1;
  key

(* [0, 1). *)
let uniform s = Nx.item [] (Nx.Rng.uniform ~key:(next_key s) level_dtype [||])
let uniforms s n = Nx.to_array (Nx.Rng.uniform ~key:(next_key s) level_dtype [| n |])

(* [randint(k, (), 0, bound)]: a uniform integer in [0; bound). *)
let int_below s bound =
  let high = Nx.scalar Nx.int32 (Int32.of_int bound) in
  Int32.to_int (Nx.item [] (Nx.Rng.randint ~key:(next_key s) high))

(* [choice(k, 0..n-1, p)]: a categorical over [p], which need not sum to one.
   {!Nx.Rng.categorical} draws the argmax of logits plus Gumbel noise where Jax
   searches a cumulative sum against a uniform variate: the same law, a different
   stream. A zero probability becomes a [-inf] logit, which is never drawn; a row
   of zeros is only reachable from a caller that passed no weight at all, where
   the reference's search returns category 0. *)
let choice s p =
  if Array.for_all (fun pi -> Float.equal pi 0.) p
  then 0
  else (
    let logits = Nx.log (Nx.create level_dtype [| Array.length p |] p) in
    Int64.to_int (Nx.item [] (Nx.Rng.categorical ~key:(next_key s) logits)))

(* -------------------------------------------------------------------------- *)
(* Shapes and geometry. *)

(* What [sample_dimensions] (§3.1.2) produces: a rectangle's half extents or a
   circle's radius. The reference also stores the other kind's junk values — a
   rectangle's radius, a circle's half extents — which nothing reads. *)
type drawn_shape =
  | Drawn_rect of float * float
  | Drawn_circle of float

let half_extents = function
  | Drawn_rect (half_w, half_h) -> half_w, half_h
  | Drawn_circle radius -> radius, radius

let dimensions_of shape =
  let half_w, half_h = half_extents shape in
  2. *. half_w, 2. *. half_h

let radius_of = function
  | Drawn_circle radius -> radius
  | Drawn_rect _ -> 0.

(* The largest half-diagonal: the margin a shape keeps from the walls. *)
let largest_extent shape =
  let half_w, half_h = half_extents shape in
  Float.max
    (Float.sqrt 2. *. half_w)
    (Float.max (Float.sqrt 2. *. half_h) (radius_of shape))

(* Mass at density one, which is what the fixate chance reads. *)
let area_of = function
  | Drawn_rect (half_w, half_h) -> 4. *. half_w *. half_h
  | Drawn_circle radius -> Float.pi *. radius *. radius

let rotate angle (x, y) =
  let c = Float.cos angle
  and s = Float.sin angle in
  (x *. c) -. (y *. s), (x *. s) +. (y *. c)

let add_xy (x1, y1) (x2, y2) = x1 +. x2, y1 +. y2
let neg_xy (x, y) = -.x, -.y

(* §3.1.2. Both caps follow from the shape budget: [max_shape_size] is the
   diagonal of the largest rectangle and [circle_max_size_coeff] scales a
   circle's radius against it. The large-dimension scale stretches one axis of a
   rectangle, which is how long thin props appear. *)
let sample_dimensions s ~is_rect =
  let cap_rect = ued_max_shape_size /. 2. /. Float.sqrt 2. in
  let cap_circle = ued_max_shape_size /. 2. *. circle_size_coeff in
  let u = uniforms s 2 in
  let draw i =
    if is_rect
    then (u.(i) *. (cap_rect -. min_rect_half_size)) +. min_rect_half_size
    else min_rect_half_size
  in
  let half_w = ref (draw 0)
  and half_h = ref (draw 1) in
  let axis = int_below s 2 in
  let scale = if uniform s < large_rect_dim_chance then large_rect_dim_scale else 1. in
  if axis = 0 then half_w := !half_w *. scale else half_h := !half_h *. scale;
  let u = uniform s in
  let radius =
    if is_rect then 0. else (u *. (cap_circle -. min_circle_size)) +. min_circle_size
  in
  if is_rect then Drawn_rect (!half_w, !half_h) else Drawn_circle radius

(* A point on a shape, in its own frame: the anchor a joint attaches to, or a
   thruster's nozzle. §3.1.3: a rectangle's is uniform over its box, a circle's
   is a polar draw around a possible centre. *)
let anchor_on s shape ~on_centre =
  match shape with
  | Drawn_rect (half_w, half_h) ->
    let u = uniforms s 2 in
    ((2. *. u.(0)) -. 1.) *. half_w, ((2. *. u.(1)) -. 1.) *. half_h
  | Drawn_circle radius ->
    let centre = uniform s < if on_centre then 1. else 0. in
    let theta = uniform s *. 2. *. Float.pi in
    let r = uniform s *. radius in
    if centre then 0., 0. else r *. Float.cos theta, r *. Float.sin theta

(* §3.3.2's visibility test: with both bodies pinned at the joint and free to
   turn, is the small one at least partly outside the big one? A candidate that
   fails it is still a candidate, only a worse one. *)
let min_rect_distance ~half_extents:(half_w, half_h) (px, py) =
  Float.min (half_w -. Float.abs px) (half_h -. Float.abs py)

let max_rect_distance ~half_extents:(half_w, half_h) (px, py) =
  let dx = Float.max (Float.abs (half_w -. px)) (Float.abs (-.half_w -. px)) in
  let dy = Float.max (Float.abs (half_h -. py)) (Float.abs (-.half_h -. py)) in
  Float.sqrt ((dx *. dx) +. (dy *. dy))

let is_showing ~(small : drawn_shape) ~(big : drawn_shape) small_anchor big_anchor =
  match small, big with
  | Drawn_circle _, Drawn_circle _ -> false
  | Drawn_circle radius, Drawn_rect _ ->
    min_rect_distance ~half_extents:(half_extents big) big_anchor
    +. connect_visibility_min
    < radius
  | Drawn_rect _, Drawn_circle radius ->
    max_rect_distance ~half_extents:(half_extents small) small_anchor
    > radius +. connect_visibility_min
  | Drawn_rect _, Drawn_rect _ ->
    max_rect_distance ~half_extents:(half_extents small) small_anchor
    > min_rect_distance ~half_extents:(half_extents big) big_anchor
      +. connect_visibility_min

(* -------------------------------------------------------------------------- *)
(* A host view of a level, by slot.

   A joint, a thruster and a role use the unified shape index — polygons first,
   then circles — and a sampler has to go back and forth between it and the two
   containers. *)

(* A sample is built on the host and placed at the end. *)
type host_level = Nx.host Level.f32

type slot =
  | Polygon of int
  | Circle of int

let global_index spec = function
  | Polygon slot -> slot
  | Circle slot -> spec.Spec.num_polygons + slot

let num_polygon_slots (l : host_level) =
  Nx.shape l.Level.state.State.polygon.Body.active |> fun s -> s.(0)

let num_circle_slots (l : host_level) =
  Nx.shape l.Level.state.State.circle.Body.active |> fun s -> s.(0)

let active_of (l : host_level) = function
  | Polygon slot -> (Nx.to_array l.Level.state.State.polygon.Body.active).(slot)
  | Circle slot -> (Nx.to_array l.Level.state.State.circle.Body.active).(slot)

let is_active l slot = not (Float.equal (active_of l slot) 0.)

let position_of (l : host_level) = function
  | Polygon slot ->
    let a = Nx.to_array l.Level.state.State.polygon.Body.position in
    a.(2 * slot), a.((2 * slot) + 1)
  | Circle slot ->
    let a = Nx.to_array l.Level.state.State.circle.Body.position in
    a.(2 * slot), a.((2 * slot) + 1)

let rotation_of (l : host_level) = function
  | Polygon slot -> (Nx.to_array l.Level.state.State.polygon.Body.rotation).(slot)
  | Circle slot -> (Nx.to_array l.Level.state.State.circle.Body.rotation).(slot)

let inverse_mass_of (l : host_level) = function
  | Polygon slot -> (Nx.to_array l.Level.state.State.polygon.Body.inverse_mass).(slot)
  | Circle slot -> (Nx.to_array l.Level.state.State.circle.Body.inverse_mass).(slot)

let role_of (l : host_level) = function
  | Polygon slot ->
    Int32.to_int (Nx.to_array l.Level.state.State.role.State.Role.polygon).(slot)
  | Circle slot ->
    Int32.to_int (Nx.to_array l.Level.state.State.role.State.Role.circle).(slot)

(* The stored local vertices of a body, which are its shape without its pose: the
   bounding box of the first [n_vertices] of them is the half extents a rotated
   body is clamped and tested with. *)
let extent_of (l : host_level) = function
  | Circle slot ->
    Drawn_circle (Nx.to_array l.Level.state.State.circle.Body.radius).(slot)
  | Polygon slot ->
    let max_vertices =
      Nx.shape l.Level.state.State.polygon.Body.vertices |> fun s -> s.(1)
    in
    let n =
      Int32.to_int (Nx.to_array l.Level.state.State.polygon.Body.n_vertices).(slot)
    in
    let vertices = Nx.to_array l.Level.state.State.polygon.Body.vertices in
    let base = slot * max_vertices in
    let min_x = ref Float.infinity
    and max_x = ref Float.neg_infinity
    and min_y = ref Float.infinity
    and max_y = ref Float.neg_infinity in
    for k = 0 to n - 1 do
      let x = vertices.(2 * (base + k))
      and y = vertices.((2 * (base + k)) + 1) in
      min_x := Float.min !min_x x;
      max_x := Float.max !max_x x;
      min_y := Float.min !min_y y;
      max_y := Float.max !max_y y
    done;
    Drawn_rect ((!max_x -. !min_x) /. 2., (!max_y -. !min_y) /. 2.)

(* [count_roles] with the fixture included, which is what [get_role] asks. *)
let count_role (l : host_level) role =
  let count_in ~flags ~roles n =
    let count = ref 0 in
    for i = 0 to n - 1 do
      if (not (Float.equal flags.(i) 0.)) && Int32.to_int roles.(i) = role then incr count
    done;
    !count
  in
  count_in
    ~flags:(Nx.to_array l.Level.state.State.polygon.Body.active)
    ~roles:(Nx.to_array l.Level.state.State.role.State.Role.polygon)
    (num_polygon_slots l)
  + count_in
      ~flags:(Nx.to_array l.Level.state.State.circle.Body.active)
      ~roles:(Nx.to_array l.Level.state.State.role.State.Role.circle)
      (num_circle_slots l)

(* §3.1.4: at most one role-1 and one role-2 shape ever exist, role 3 is only
   drawn once both exist, and role 0 only then too. *)
let get_role s l ~initial_p =
  let needs_ball = count_role l 1 = 0 in
  let needs_goal = count_role l 2 = 0 in
  let needs_lava = count_role l 3 = 0 in
  let other = (not needs_ball) && not needs_goal in
  let weight ok p = if ok then p else 0. in
  choice
    s
    [| weight other initial_p.(0)
     ; weight needs_ball initial_p.(1)
     ; weight needs_goal initial_p.(2)
     ; weight (other && needs_lava) (initial_p.(3) /. 3.)
    |]

(* How many active joints a body already has: a rectangle tolerates two, a circle
   one (§3.3.2). *)
let connections (l : host_level) index =
  let a = Nx.to_array l.Level.state.State.joint.Joint.a_index
  and b = Nx.to_array l.Level.state.State.joint.Joint.b_index
  and active = Nx.to_array l.Level.state.State.joint.Joint.active in
  let count = ref 0 in
  for i = 0 to Array.length active - 1 do
    if
      (not (Float.equal active.(i) 0.))
      && (Int32.to_int a.(i) = index || Int32.to_int b.(i) = index)
    then incr count
  done;
  !count

let count_revolute_joints (l : host_level) =
  let fixed = Nx.to_array l.Level.state.State.joint.Joint.is_fixed
  and active = Nx.to_array l.Level.state.State.joint.Joint.active in
  let count = ref 0 in
  for i = 0 to Array.length active - 1 do
    if (not (Float.equal active.(i) 0.)) && Float.equal fixed.(i) 0. then incr count
  done;
  !count

(* -------------------------------------------------------------------------- *)
(* Primitives. *)

(* {!Pairing} is a property of the capacity and {!propose} is handed a state, so
   the capacity is read back out of the arrays. The shape counts are their
   lengths; the fixture count — the one capacity field a state does not record —
   from the polygon-pair count, which is [P (P - 1) / 2 - SF (SF - 1) / 2]. *)
let spec_of_state (t : ('s, 'd) State.s) =
  let num_polygons = Nx.shape t.State.polygon.Body.active |> fun s -> s.(0) in
  let num_circles = Nx.shape t.State.circle.Body.active |> fun s -> s.(0) in
  let num_pairs =
    Nx.shape t.State.contact.Contact.polygon_polygon.Contact.Manifold.active
    |> fun s -> s.(0)
  in
  let span =
    Int.max 0 (1 + (4 * ((num_polygons * (num_polygons - 1)) - (2 * num_pairs))))
  in
  let num_static_fixated =
    (1 + Float.to_int (Float.sqrt (Float.of_int span) +. 0.5)) / 2
  in
  { Spec.default with
    Spec.num_polygons
  ; num_circles
  ; num_static_fixated = Int.max 0 (Int.min num_polygons num_static_fixated)
  }

let propose ~count (state : ('s, 'd) State.s) f key =
  let count = Int.max 1 count in
  let pairing = Pairing.create (spec_of_state state) in
  let keys = Nx.Rng.split ~n:count key in
  let score (candidate, penalty) =
    Nx.add penalty (Collision.contacts pairing candidate)
  in
  let first = f keys.(0) state in
  let best = ref (fst first)
  and best_score = ref (score first) in
  for i = 1 to count - 1 do
    let candidate = f keys.(i) state in
    let candidate_score = score candidate in
    (* Strictly better, so the first of two equal candidates wins, as the
       reference's [argmin] does. *)
    let better = Nx.less candidate_score !best_score in
    best
    := Nx.Ptree.map2
         (State.ptree ())
         (fun _path new_ old -> Nx.where better new_ old)
         (fst candidate)
         !best;
    best_score := Nx.minimum !best_score candidate_score
  done;
  !best

let permute spec key state = State.permute spec key state

(* -------------------------------------------------------------------------- *)
(* Kinetic mutators (§3.3.1, §3.3.2, §3.3.7).

   Each takes the candidate's key stream and returns the candidate with the
   penalty a proposal filter adds: zero, or the bias the reference gives a joint
   whose two bodies cannot both be seen. *)

(* Where a loose body is drawn. The reference narrows the box to one half for the
   two goal roles so that the pair starts apart; the margin is the body's own
   half-diagonal, so nothing is drawn through a wall, and the box starts at the
   floor. *)
let sample_position s ~spec (shape : drawn_shape) ~role =
  let left, right, _, top = floor_extent spec in
  let largest = largest_extent shape in
  let min_x = left +. largest
  and max_x = Float.max (left +. largest) (right -. largest)
  and min_y = floor_top +. largest
  and max_y = Float.max (floor_top +. largest) (top -. largest) in
  let biased = uniform s < goal_body_opposite_side_chance in
  let middle = (left +. right) /. 2. in
  let min_x, max_x =
    if (not biased) || (role <> 1 && role <> 2)
    then min_x, max_x
    else if role = 1
    then min_x, Float.max min_x (Float.min max_x middle)
    else Float.min max_x (middle +. min_x), max_x
  in
  let u = uniforms s 2 in
  min_x +. (u.(0) *. (max_x -. min_x)), min_y +. (u.(1) *. (max_y -. min_y))

let add_body (l : host_level) (shape : drawn_shape) ~position ~rotation ~fixated ~role =
  match shape with
  | Drawn_rect _ ->
    let l, _, index =
      Level.add_rectangle
        l
        ~position
        ~dimensions:(dimensions_of shape)
        ~rotation
        ~density:1.
        ~friction:1.
        ~restitution:0.
        ~mode:1
        ~fixated
        ~role
        ()
    in
    l, Some index
  | Drawn_circle radius ->
    let l, _, index =
      Level.add_circle
        l
        ~position
        ~radius
        ~rotation
        ~density:1.
        ~friction:1.
        ~restitution:0.
        ~mode:1
        ~fixated
        ~role
        ()
    in
    l, Some index

(* [mutate_add_shape]. A loose body: nothing pins it, so the only thing that can
   go wrong is that it lands inside something else, which is the proposal
   filter's job. *)
let add_shape (t : t) s ~force_no_fixate l =
  let spec = t.spec in
  let polygons, circles, _, _ = Level.num_active l in
  let space_rect = polygons < spec.Spec.num_polygons
  and space_circle = circles < spec.Spec.num_circles in
  if not (space_rect || space_circle)
  then l, 0.
  else (
    let is_rect = if space_rect && space_circle then uniform s < 0.5 else space_rect in
    let role = get_role s l ~initial_p:[| 1.; 1.; 1.; 1. |] in
    let shape = sample_dimensions s ~is_rect in
    let rotation = uniform s *. 2. *. Float.pi in
    let x, y = sample_position s ~spec shape ~role in
    let fixate_chance =
      Float.min
        fixate_chance_max
        (fixate_chance_min +. (area_of shape *. fixate_chance_scale))
    in
    let fixated = (not force_no_fixate) && uniform s < fixate_chance in
    let bottom_bias = if role = 0 then 0. else fixate_bottom_bias in
    let drop = uniform s < bottom_bias in
    let _, _, _, top = floor_extent spec in
    let half_height = top /. 2. in
    let y = if fixated && drop && y >= half_height then y -. half_height else y in
    fst (add_body l shape ~position:(x, y) ~rotation ~fixated ~role), 0.)

(* The weight of each body as a joint target (§3.3.2): fixated bodies are
   unlikely, a rectangle tolerates two joints and a circle one. *)
let target_weights (t : t) l =
  let spec = t.spec in
  let np = spec.Spec.num_polygons
  and nc = spec.Spec.num_circles
  and nf = spec.Spec.num_static_fixated in
  let weight slot =
    if not (is_active l slot)
    then 0.
    else if Float.equal (inverse_mass_of l slot) 0.
    then connect_to_fixated_coeff
    else 1.
  in
  let rect =
    Array.init np (fun i ->
      if i < nf
      then 0.
      else weight (Polygon i) *. Float.max 0. (Float.of_int (2 - connections l i) /. 2.))
  and circle =
    Array.init nc (fun i -> if connections l (np + i) = 0 then weight (Circle i) else 0.)
  in
  rect, circle

let total weights = Array.fold_left (fun sum w -> sum +. w) 0. weights

(* [mutate_add_connected_shape]: a body hung from one already in the level, at a
   random point of each, which is how a level gets machinery instead of
   furniture. The new body is never fixated, and the joint can be a pin or a
   motor. *)
let add_connected_shape (t : t) s ~force_rjoint l =
  let spec = t.spec in
  let np = spec.Spec.num_polygons
  and nf = spec.Spec.num_static_fixated in
  let polygons, circles, joints, _ = Level.num_active l in
  let space_rect = polygons < spec.Spec.num_polygons
  and space_circle = circles < spec.Spec.num_circles
  and space_joint = joints < spec.Spec.num_joints in
  let shapes_present = polygons > nf || circles > 0 in
  if not ((space_rect || space_circle) && space_joint && shapes_present)
  then l, 0.
  else (
    let rect_weights, circle_weights = target_weights t l in
    let rect_target = polygons > nf in
    let circle_target = circles > 0 && total circle_weights > 0. in
    let is_target_rect =
      (if rect_target && circle_target
       then uniform s < 0.5
       else rect_target && not circle_target)
      || not space_rect
    in
    let is_rect =
      (if space_rect && space_circle then uniform s < 0.5 else space_rect)
      || ((not is_target_rect) && space_rect)
    in
    let shape = sample_dimensions s ~is_rect in
    let rotation = uniform s *. 2. *. Float.pi in
    let is_rjoint =
      uniform s < 0.5 || force_rjoint || count_revolute_joints l < min_revolute_joints
    in
    let new_anchor = anchor_on s shape ~on_centre:true in
    (* The fallbacks keep the categorical well defined when every body of a kind
       is already fully jointed: the reference then draws over the active flags,
       fixtures included. *)
    let rect_weights =
      if total rect_weights = 0.
      then Array.init np (fun i -> if is_active l (Polygon i) then 1. else 0.)
      else rect_weights
    in
    let circle_weights =
      if total circle_weights = 0.
      then
        Array.init spec.Spec.num_circles (fun i ->
          if is_active l (Circle i) then 1. else 0.)
      else circle_weights
    in
    let target =
      if is_target_rect
      then Polygon (choice s rect_weights)
      else Circle (choice s circle_weights)
    in
    let target_anchor = anchor_on s (extent_of l target) ~on_centre:true in
    let target_role = role_of l target in
    let initial_p =
      match target_role with
      | 0 -> [| 1.; 1.; 1.; 1. |]
      | 1 -> [| 1.; 0.; 1.; 0. |]
      | 2 -> [| 1.; 1.; 0.; 0. |]
      | _ -> [| 1.; 0.; 0.; 1. |]
    in
    let role = get_role s l ~initial_p in
    let anchor =
      add_xy (position_of l target) (rotate (rotation_of l target) target_anchor)
    in
    let position = add_xy anchor (rotate rotation (neg_xy new_anchor)) in
    let l, new_index = add_body l shape ~position ~rotation ~fixated:false ~role in
    let new_index =
      match new_index with
      | Some index -> index
      | None -> global_index spec (if is_rect then Polygon polygons else Circle circles)
    in
    let target_index = global_index spec target in
    (* Ordered so that [a] is the smaller shape index, as the reference orders
       it. *)
    let a_index, a_position, b_index, b_position =
      if new_index < target_index
      then new_index, new_anchor, target_index, target_anchor
      else target_index, target_anchor, new_index, new_anchor
    in
    let channel =
      if spec.Spec.num_motor_bindings <= 1
      then 0
      else int_below s spec.Spec.num_motor_bindings
    in
    let l =
      if is_rjoint
      then (
        let motor_on = uniform s < motor_on_chance in
        let motor_speed =
          motor_min_speed +. (uniform s *. (motor_max_speed -. motor_min_speed))
        in
        let motor_power =
          if is_rect && is_target_rect
          then motor_min_power +. (uniform s *. (motor_max_power -. motor_min_power))
          else
            motor_min_power
            +. (uniform s *. (Float.max motor_min_power wheel_max_power -. motor_min_power)
               )
        in
        let limited = uniform s < joint_limit_chance && is_rect && is_target_rect in
        let min_rotation = -.joint_limit_max +. (uniform s *. joint_limit_max) in
        let max_rotation = uniform s *. joint_limit_max in
        let limits = if limited then Some (min_rotation, max_rotation) else None in
        fst
          (Level.add_joint
             l
             ~a:a_index
             ~b:b_index
             ~a_position
             ~b_position
             ~motor_on
             ~motor_speed
             ~motor_power
             ?limits
             ~channel
             ()))
      else (
        (* A fixed joint holds the relative angle the two bodies are at, which the
           reference stores in the joint's rotation field. *)
        let relative =
          if new_index < target_index
          then rotation -. rotation_of l target
          else rotation_of l target -. rotation
        in
        let l, slot =
          Level.add_joint
            l
            ~a:a_index
            ~b:b_index
            ~a_position
            ~b_position
            ~fixed:true
            ~channel
            ()
        in
        { l with
          Level.state =
            { l.Level.state with
              State.joint =
                { l.Level.state.State.joint with
                  Joint.rotation =
                    Nx.set
                      [ Nx.I slot ]
                      (Nx.scalar level_dtype relative)
                      l.Level.state.State.joint.Joint.rotation
                }
            }
        })
    in
    let valid =
      is_showing ~small:shape ~big:(extent_of l target) new_anchor target_anchor
      && is_showing ~small:(extent_of l target) ~big:shape target_anchor new_anchor
    in
    l, if valid then 0. else connect_no_visibility_bias)

(* [mutate_add_thruster]: a nozzle on a body that can move, at a random point of
   it, pointing away from the centre most of the time. The power scales with the
   body's mass, so a heavy body is not under-powered. *)
let add_thruster (t : t) s l =
  let spec = t.spec in
  let np = spec.Spec.num_polygons
  and nc = spec.Spec.num_circles in
  let _, _, _, thrusters = Level.num_active l in
  let weights =
    Array.init (np + nc) (fun i ->
      let slot = if i < np then Polygon i else Circle (i - np) in
      if (not (is_active l slot)) || Float.equal (inverse_mass_of l slot) 0.
      then 0.
      else 1.)
  in
  if thrusters >= spec.Spec.num_thrusters || total weights = 0.
  then l
  else (
    let index = choice s weights in
    let target = if index < np then Polygon index else Circle (index - np) in
    let local = anchor_on s (extent_of l target) ~on_centre:false in
    let sign = if uniform s > 0.5 then 1. else -1. in
    let direction =
      let d = sign *. fst local, sign *. snd local in
      if Float.equal (fst d) 0. && Float.equal (snd d) 0. then 1., 0. else d
    in
    let rotation =
      if uniform s < thruster_align_com_chance
      then Float.atan2 (snd direction) (fst direction)
      else uniform s *. 2. *. Float.pi
    in
    let scale = thruster_power_scale_min +. (uniform s *. thruster_power_scale_span) in
    let mass =
      let inverse_mass = inverse_mass_of l target in
      if Float.equal inverse_mass 0. then 1. else 1. /. inverse_mass
    in
    let power = mass *. thruster_power_multiplier *. scale in
    let channel =
      if spec.Spec.num_thruster_bindings <= 1
      then 0
      else int_below s spec.Spec.num_thruster_bindings
    in
    fst
      (Level.add_thruster
         l
         ~object_index:(global_index spec target)
         ~position:local
         ~rotation
         ~power
         ~channel
         ()))

(* [add_filtered_shape] / [add_filtered_connected_shape]: [count] proposals from
   [mutate], the one with the fewest contacts wins. The penalty a mutator returns
   is a host float, so it enters the filter as a 0-d tensor. *)
let propose_at ~count (l : host_level) mutate s =
  let dt = Nx.dtype l.Level.state.State.gravity in
  let state =
    propose
      ~count
      l.Level.state
      (fun key candidate ->
         let candidate, penalty =
           mutate (stream key) { l with Level.state = candidate }
         in
         candidate.Level.state, Nx.scalar dt penalty)
      (next_key s)
  in
  { l with Level.state }

(* The reference's step (6): swapping the two roles removes the left/right bias
   from the distribution, so no side of the arena is the agent's. *)
let swap_goal_roles (state : ('s, 'd) State.s) =
  let swap x =
    Nx.where
      (Nx.equal_s x 2l)
      (Nx.full_like x 1l)
      (Nx.where (Nx.equal_s x 1l) (Nx.full_like x 2l) x)
  in
  { state with
    State.role =
      { state.State.role with
        State.Role.polygon = swap state.State.role.State.Role.polygon
      ; State.Role.circle = swap state.State.role.State.Role.circle
      }
  }

(* §3.2. The reference's twelve key groups become the draws in this order, one
   key per decision, so the level is a function of the sampler's key. *)
let sample_kinetic (t : t) s =
  let spec = t.spec in
  let np = spec.Spec.num_polygons
  and nc = spec.Spec.num_circles
  and nf = spec.Spec.num_static_fixated
  and nt = spec.Spec.num_thrusters in
  let small = np + nc <= small_capacity_shapes in
  let count = if small then 1 else t.proposals in
  let never_fixate = small in
  let level = Level.create level_dtype spec in
  (* (1) the floor's role. *)
  let floor_role = choice s t.floor_role_distribution in
  let level = Level.set_goal level ~shape:0 ~role:floor_role in
  (* (2) the goal pair: two bodies, one of each role, at most one of them pinned
     so the pair is not static. *)
  let green_free = uniform s < 0.5 || floor_role = 2 in
  let level =
    propose_at
      ~count
      level
      (fun s l -> add_shape t s ~force_no_fixate:(green_free || never_fixate) l)
      s
  in
  let level =
    propose_at
      ~count
      level
      (fun s l -> add_shape t s ~force_no_fixate:((not green_free) || never_fixate) l)
      s
  in
  (* (3) at least one controllable dimension: a motor, a thruster or both. *)
  let force_thruster, force_motor = [| 0, 1; 1, 0; 1, 1 |].(int_below s 3) in
  let level =
    if force_motor = 1
    then
      propose_at ~count level (fun s l -> add_connected_shape t s ~force_rjoint:true l) s
    else
      propose_at ~count level (fun s l -> add_shape t s ~force_no_fixate:never_fixate l) s
  in
  let level = if force_thruster = 1 then add_thruster t s level else level in
  (* (4) the rest of the shape budget: a jointed body, a loose one or nothing. *)
  let shapes_to_add = Int.max 0 (np + nc - 3 - nf) in
  let rec fill level n =
    if n = 0
    then level
    else (
      let kind =
        choice s [| add_connected_shape_chance; add_shape_chance; add_no_shape_chance |]
      in
      let level =
        if kind = 0
        then
          propose_at
            ~count
            level
            (fun s l -> add_connected_shape t s ~force_rjoint:false l)
            s
        else if kind = 1
        then
          propose_at
            ~count
            level
            (fun s l -> add_shape t s ~force_no_fixate:never_fixate l)
            s
        else level
      in
      fill level (n - 1))
  in
  let level = fill level shapes_to_add in
  (* (5) the spare thruster slots. *)
  let rec fill_thrusters level n =
    if n = 0
    then level
    else (
      let level =
        if uniform s < t.add_thruster_chance then add_thruster t s level else level
      in
      fill_thrusters level (n - 1))
  in
  let level = fill_thrusters level (Int.max 0 (nt - 1)) in
  (* (6) remove the left/right bias, then canonicalise the entity order. *)
  let swap = uniform s < 0.5 && floor_role = 0 in
  let state = if swap then swap_goal_roles level.Level.state else level.Level.state in
  State.permute spec (next_key s) state

(* -------------------------------------------------------------------------- *)
(* Locomotion (§3.8). *)

(* [sample_uniform(k, default * (1 ± ratio))]: the exclusion bands are unused by
   the default distribution, so the draw is a plain box. *)
let sample_dimensions_within s ~(default : float * float) ~ratio =
  let u = uniforms s 2 in
  let within i d = (d *. (1. -. ratio)) +. (u.(i) *. 2. *. ratio *. d) in
  within 0 (fst default), within 1 (snd default)

(* A limb, and what hanging another one off it needs. *)
type limb =
  { dimensions : float * float
  ; position : float * float
  ; rotation : float
  ; index : int
  }

(* [δ(side, dimensions)]: where on a limb's own frame a joint sits. The gap keeps
   the two bodies from touching at the pin. *)
let side_offset ~(side : [< `Left | `Right | `Top | `Bottom ]) ~dimensions =
  let half_w = fst dimensions /. 2.
  and half_h = snd dimensions /. 2. in
  match side with
  | `Left -> locomotion_connection_gap -. half_w, 0.
  | `Right -> half_w -. locomotion_connection_gap, 0.
  | `Top -> 0., half_h -. locomotion_connection_gap
  | `Bottom -> 0., locomotion_connection_gap -. half_h

let motor_channel spec channel =
  Int.min (Int.max 0 channel) (Int.max 0 (spec.Spec.num_motor_bindings - 1))

(* [add_poly_connection]: a rectangle hung off [parent] with a motorised revolute
   joint that has ±π/4 of travel. The joint's two anchors are the pair of side
   offsets, and the child's centre follows from them.

   [None] when the capacity has no room for the body or for the joint: a sampler
   must not raise, and a capacity that cannot hold a limb is a level with one
   limb fewer. *)
let add_limb
      l
      ~spec
      ~(parent : limb)
      ~dimensions
      ~parent_side
      ~child_side
      ~relative_rotation
      ~channel
  =
  let polygons, _, joints, _ = Level.num_active l in
  if polygons >= spec.Spec.num_polygons || joints >= spec.Spec.num_joints
  then l, None
  else (
    let a_position = side_offset ~side:parent_side ~dimensions:parent.dimensions in
    let rotation = parent.rotation +. relative_rotation in
    let b_position = side_offset ~side:child_side ~dimensions in
    let anchor = add_xy parent.position (rotate parent.rotation a_position) in
    let position = add_xy anchor (rotate rotation (neg_xy b_position)) in
    let l, _, index =
      Level.add_rectangle
        l
        ~position
        ~dimensions
        ~rotation
        ~density:1.
        ~friction:1.
        ~restitution:0.
        ~mode:1
        ()
    in
    let l, _ =
      Level.add_joint
        l
        ~a:parent.index
        ~b:index
        ~a_position
        ~b_position
        ~motor_on:true
        ~motor_speed:1.
        ~motor_power:locomotion_motor_power
        ~limits:(-.locomotion_motor_limit, locomotion_motor_limit)
        ~channel:(motor_channel spec channel)
        ()
    in
    l, Some { dimensions; position; rotation; index })

(* [fix_out_of_bounds]: the torso starts at the origin, so the whole body is
   shifted until it stands clear of the walls and just above the floor. Circles
   are not in the box: the goal is added afterwards, and the reference does not
   move it. *)
let fix_out_of_bounds (l : host_level) ~spec =
  let nf = spec.Spec.num_static_fixated in
  let np = spec.Spec.num_polygons in
  let max_vertices = spec.Spec.max_vertices in
  let positions = Nx.to_array l.Level.state.State.polygon.Body.position
  and rotations = Nx.to_array l.Level.state.State.polygon.Body.rotation
  and vertices = Nx.to_array l.Level.state.State.polygon.Body.vertices
  and n_vertices = Nx.to_array l.Level.state.State.polygon.Body.n_vertices
  and active = Nx.to_array l.Level.state.State.polygon.Body.active in
  let _, right, _, _ = floor_extent spec in
  let min_x = ref Float.infinity
  and max_x = ref Float.neg_infinity
  and min_y = ref Float.infinity in
  for slot = nf to np - 1 do
    if not (Float.equal active.(slot) 0.)
    then (
      let n = Int32.to_int n_vertices.(slot) in
      for k = 0 to n - 1 do
        let base = ((slot * max_vertices) + k) * 2 in
        let x, y = rotate rotations.(slot) (vertices.(base), vertices.(base + 1)) in
        let x = x +. positions.(2 * slot)
        and y = y +. positions.((2 * slot) + 1) in
        min_x := Float.min !min_x x;
        max_x := Float.max !max_x x;
        min_y := Float.min !min_y y
      done)
  done;
  if Float.equal !min_x Float.infinity
  then l
  else (
    let to_right = Float.max 0. (locomotion_wall_margin -. !min_x) in
    let to_left = Float.max 0. (!max_x -. (right -. locomotion_wall_margin)) in
    let dx = to_right -. to_left in
    let dy = Float.max 0. (floor_top +. locomotion_ground_clearance -. !min_y) in
    let shift =
      Array.init (2 * np) (fun i ->
        if i / 2 < nf then 0. else if i land 1 = 0 then dx else dy)
    in
    let delta = Nx.create level_dtype [| 2 |] [| dx; dy |] in
    { l with
      Level.state =
        { l.Level.state with
          State.polygon =
            { l.Level.state.State.polygon with
              Body.position =
                Nx.add
                  l.Level.state.State.polygon.Body.position
                  (Nx.create level_dtype [| np; 2 |] shift)
            }
        ; joint =
            { l.Level.state.State.joint with
              Joint.global_position =
                Nx.add l.Level.state.State.joint.Joint.global_position delta
            }
        }
    })

(* The torso: the one body the task needs. [None] when the capacity has no room
   for it, which leaves a bare arena rather than raising. *)
let add_torso level ~spec ~position ~dimensions =
  let polygons, _, _, _ = Level.num_active level in
  if polygons >= spec.Spec.num_polygons
  then level, None
  else (
    let level, _, index =
      Level.add_rectangle
        level
        ~position
        ~dimensions
        ~density:1.
        ~friction:1.
        ~restitution:0.
        ~mode:1
        ~role:1
        ()
    in
    level, Some { dimensions; position; rotation = 0.; index })

(* One leg per side, splayed outwards, an ankle on each, and the extra leg. The
   friction and density ranges are zero by default, so every limb is 1/1. Each
   add is skipped when the capacity has no room for it, so a small capacity gets
   a shorter body and never an exception. *)
let add_morphology level ~spec ~(body : limb) s =
  let leg_dimensions =
    [| sample_dimensions_within s ~default:locomotion_leg_dimensions ~ratio:0.5
     ; sample_dimensions_within s ~default:locomotion_leg_dimensions ~ratio:0.5
    |]
  in
  let ankle_dimensions =
    [| sample_dimensions_within s ~default:locomotion_ankle_dimensions ~ratio:0.5
     ; sample_dimensions_within s ~default:locomotion_ankle_dimensions ~ratio:0.5
    |]
  in
  let level, left_leg =
    add_limb
      level
      ~spec
      ~parent:body
      ~dimensions:leg_dimensions.(0)
      ~parent_side:`Left
      ~child_side:`Top
      ~relative_rotation:(-.locomotion_leg_splay)
      ~channel:0
  in
  let level, right_leg =
    add_limb
      level
      ~spec
      ~parent:body
      ~dimensions:leg_dimensions.(1)
      ~parent_side:`Right
      ~child_side:`Top
      ~relative_rotation:locomotion_leg_splay
      ~channel:1
  in
  let level, _ =
    match left_leg with
    | None -> level, None
    | Some parent ->
      add_limb
        level
        ~spec
        ~parent
        ~dimensions:ankle_dimensions.(0)
        ~parent_side:`Bottom
        ~child_side:`Top
        ~relative_rotation:0.
        ~channel:2
  in
  let level, _ =
    match right_leg with
    | None -> level, None
    | Some parent ->
      add_limb
        level
        ~spec
        ~parent
        ~dimensions:ankle_dimensions.(1)
        ~parent_side:`Bottom
        ~child_side:`Top
        ~relative_rotation:0.
        ~channel:3
  in
  (* The extra leg: its parent is drawn from the torso and the two legs, and its
     motor channel from below the last one, as the reference draws it. *)
  let room =
    Int.min
      (spec.Spec.num_polygons - spec.Spec.num_static_fixated - 3 - 2)
      (spec.Spec.num_joints - 2 - 2)
  in
  if room < locomotion_extra_legs
  then level
  else (
    let parent =
      match int_below s 3 with
      | 0 -> body
      | 1 -> Option.value left_leg ~default:body
      | _ -> Option.value right_leg ~default:body
    in
    let dimensions =
      sample_dimensions_within s ~default:locomotion_leg_dimensions ~ratio:0.5
    in
    let channel =
      if spec.Spec.num_motor_bindings <= 1
      then 0
      else int_below s (spec.Spec.num_motor_bindings - 1)
    in
    fst
      (add_limb
         level
         ~spec
         ~parent
         ~dimensions
         ~parent_side:`Bottom
         ~child_side:`Top
         ~relative_rotation:0.
         ~channel))

let sample_locomotion (t : t) s =
  let spec = t.spec in
  let left, right, _, _ = floor_extent spec in
  let width = right -. left in
  let mirrored = uniform s < 0.5 in
  let place_xy (x, y) = if mirrored then width -. x, y else x, y in
  let level = Level.create level_dtype spec in
  (* The torso starts at the origin, or mirrored across the arena. Its rotation
     range is zero by default, so the body starts level. *)
  let dimensions =
    sample_dimensions_within s ~default:locomotion_body_dimensions ~ratio:0.5
  in
  let level, body = add_torso level ~spec ~position:(place_xy (0., 0.)) ~dimensions in
  let level =
    match body with
    | None -> level
    | Some body -> add_morphology level ~spec ~body s
  in
  let level = fix_out_of_bounds level ~spec in
  (* The goal: a fixated circle to one side, at the reference's height. *)
  let goal_span =
    Float.max 0. ((locomotion_goal_x_ratio *. width) -. locomotion_goal_x)
  in
  let goal_x = locomotion_goal_x +. (uniform s *. goal_span) in
  let _, circles, _, _ = Level.num_active level in
  let level =
    if circles >= spec.Spec.num_circles
    then level
    else (
      let level, _, _ =
        Level.add_circle
          level
          ~position:(place_xy (goal_x, locomotion_goal_y))
          ~radius:locomotion_goal_radius
          ~rotation:0.
          ~density:1.
          ~friction:1.
          ~restitution:0.
          ~mode:1
          ~fixated:true
          ~role:2
          ()
      in
      level)
  in
  let floor_role = choice s t.floor_role_distribution in
  let level = Level.set_goal level ~shape:0 ~role:floor_role in
  State.permute spec (next_key s) level.Level.state

(* -------------------------------------------------------------------------- *)
(* The samplers. *)

let sample t key =
  let s = stream (host_key key) in
  let state =
    match t.family with
    | `Kinetic -> sample_kinetic t s
    | `Locomotion -> sample_locomotion t s
  in
  State.place (Nx.Rng.placement key) (State.recompute_mass state)
