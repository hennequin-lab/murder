(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The solver works on the two body containers as one array of shapes, because
   a pair type's two sides land in different containers and every row is a
   gather of two rows and a scatter of two rows. Combining them once per pass
   keeps one vocabulary — shape index, velocity row, inverse mass — through the
   whole module, and the split back is two slices. *)
type ('a, 'd) bodies =
  { position : 'a
  ; rotation : 'a
  ; velocity : 'a
  ; angular_velocity : 'a
  ; inverse_mass : 'a
  ; inverse_inertia : 'a
  ; friction : 'a
  ; active : 'a
  }
[@@deriving ptree]

(* The tensor instance, and the description that lets a scan carry the combined
   bodies instead of a whole state. [combine]/[split] are then paid once per
   sweep rather than once per joint. *)
type ('s, 'd) b = ((float, 's, 'd) Nx.t, 'd) bodies

module Bodies_desc = struct
  type ('a, 'd) t = ('a, 'd) bodies

  let walk = walk_bodies
end

let bodies_ptree () = Nx.Ptree.instantiate (module Bodies_desc)

let combine (t : ('s, 'd) State.s) : ('s, 'd) b =
  let both a b = Nx.concatenate ~axis:0 [ a; b ] in
  { position = both t.polygon.position t.circle.position
  ; rotation = both t.polygon.rotation t.circle.rotation
  ; velocity = both t.polygon.velocity t.circle.velocity
  ; angular_velocity = both t.polygon.angular_velocity t.circle.angular_velocity
  ; inverse_mass = both t.polygon.inverse_mass t.circle.inverse_mass
  ; inverse_inertia = both t.polygon.inverse_inertia t.circle.inverse_inertia
  ; friction = both t.polygon.friction t.circle.friction
  ; active = both t.polygon.active t.circle.active
  }

let split (b : ('s, 'd) b) (t : ('s, 'd) State.s) =
  let polygons = (Nx.shape t.polygon.rotation).(0) in
  let cut x = Nx.slice [ Nx.R (0, polygons) ] x in
  let tail x = Nx.slice [ Nx.R (polygons, (Nx.shape x).(0)) ] x in
  { t with
    polygon =
      { t.polygon with
        position = cut b.position
      ; rotation = cut b.rotation
      ; velocity = cut b.velocity
      ; angular_velocity = cut b.angular_velocity
      }
  ; circle =
      { t.circle with
        position = tail b.position
      ; rotation = tail b.rotation
      ; velocity = tail b.velocity
      ; angular_velocity = tail b.angular_velocity
      }
  }

let add_rows ?combine positions values matrix =
  Vec2.scatter_rows ?combine (Nx.cast Nx.int32 positions) values matrix

let take_rows positions x = Vec2.gather_rows (Nx.cast Nx.int32 positions) x
let dot u v = Nx.sum ~axes:[ -1 ] (Nx.mul u v)

(* A slot of a joint array as a one-lane batch: [J;2] → [1;2], [J] → [1]. The
   slot is data, so it is selected with a gather, and the gather's index is
   what gives the batch axis its length. *)
let at j x = Nx.take ~axis:0 (Nx.reshape [| 1 |] j) x
let indices j (joint : ('s, 'd) Joint.j) = at j joint.a_index, at j joint.b_index

let pair_positions pairing kind =
  let pairs = Pairing.shape_indices pairing kind in
  Array.map fst pairs, Array.map snd pairs

(* {1 Contacts} *)

(* One manifold slot over a batch of pairs, per §6.1 of the note: the normal
   impulse with its penetration bias and restitution target, then the tangent
   impulse against the velocity and the accumulator the normal one just left.
   The result is expressed in the manifold's frame; the caller scatters it. *)
let solve_contact physics b ia ib (m : ('s, 'd) Contact.Manifold.m) =
  let dt = physics.Params.Physics.dt in
  let slop = physics.Params.Physics.slop in
  let gain = physics.Params.Physics.baumgarte_collision in
  let base_friction = physics.Params.Physics.base_friction in
  let pos_a = take_rows ia b.position
  and pos_b = take_rows ib b.position
  and vel_a = take_rows ia b.velocity
  and vel_b = take_rows ib b.velocity
  and ang_a = take_rows ia b.angular_velocity
  and ang_b = take_rows ib b.angular_velocity
  and im_a = take_rows ia b.inverse_mass
  and im_b = take_rows ib b.inverse_mass
  and ii_a = take_rows ia b.inverse_inertia
  and ii_b = take_rows ib b.inverse_inertia
  and mu_a = take_rows ia b.friction
  and mu_b = take_rows ib b.friction
  and active_a = take_rows ia b.active
  and active_b = take_rows ib b.active in
  let normal = m.normal
  and point = m.point in
  let r1 = Nx.sub point pos_a
  and r2 = Nx.sub point pos_b in
  let velocity_at vel ang r = Nx.add vel (Vec2.sv_cross ang r) in
  let vn =
    dot (Nx.sub (velocity_at vel_b ang_b r2) (velocity_at vel_a ang_a r1)) normal
  in
  (* The effective mass along a direction: the linear term plus each body's
     rotational term, which subtracts the squared *dot* rather than the squared
     cross product the docstring of the reference claims. *)
  let mass_at along r =
    let rn = dot r along in
    Nx.sub (dot r r) (Nx.square rn)
  in
  let inv_mass_normal =
    Nx.add
      (Nx.add im_a im_b)
      (Nx.add (Nx.mul ii_a (mass_at normal r1)) (Nx.mul ii_b (mass_at normal r2)))
  in
  let bias =
    let penetration = m.penetration in
    let overlap = Nx.minimum_s (Nx.sub slop penetration) 0. in
    Nx.mul_s (Nx.mul (Nx.div gain dt) overlap) (-1.)
  in
  let impulse_normal =
    Nx.div
      (Nx.sub (Nx.sub bias vn) m.restitution_target)
      (Vec2.zero_to_one inv_mass_normal)
  in
  let acc_normal = m.acc_normal in
  let new_acc_normal = Nx.maximum_s (Nx.add acc_normal impulse_normal) 0. in
  let delta_normal = Nx.sub new_acc_normal acc_normal in
  let impulse_normal = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] delta_normal) normal in
  let dv_a = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] im_a) (Nx.neg impulse_normal) in
  let dv_b = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] im_b) impulse_normal in
  let dw_a = Nx.mul ii_a (Vec2.cross r1 impulse_normal) in
  let dw_b = Nx.mul ii_b (Vec2.cross r2 impulse_normal) in
  let tangent = Vec2.vs_cross normal (Nx.ones_like delta_normal) in
  let dv_t =
    Nx.sub
      (velocity_at (Nx.add vel_b dv_b) (Nx.add ang_b dw_b) r2)
      (velocity_at (Nx.add vel_a dv_a) (Nx.add ang_a dw_a) r1)
  in
  let vt = dot dv_t tangent in
  let inv_mass_tangent =
    Nx.add
      (Nx.add im_a im_b)
      (Nx.add (Nx.mul ii_a (mass_at tangent r1)) (Nx.mul ii_b (mass_at tangent r2)))
  in
  let mu =
    Nx.sqrt
      (Nx.add
         (Nx.square (Nx.mul mu_a base_friction))
         (Nx.square (Nx.mul mu_b base_friction)))
  in
  let bound = Nx.mul mu new_acc_normal in
  let impulse_tangent = Nx.div (Nx.neg vt) (Vec2.zero_to_one inv_mass_tangent) in
  let acc_tangent = m.acc_tangent in
  let new_acc_tangent =
    Nx.minimum (Nx.maximum (Nx.add acc_tangent impulse_tangent) (Nx.neg bound)) bound
  in
  let delta_tangent = Nx.sub new_acc_tangent acc_tangent in
  let impulse_tangent = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] delta_tangent) tangent in
  let dv_a = Nx.sub dv_a (Nx.mul (Nx.unsqueeze ~axes:[ -1 ] im_a) impulse_tangent) in
  let dv_b = Nx.add dv_b (Nx.mul (Nx.unsqueeze ~axes:[ -1 ] im_b) impulse_tangent) in
  let dw_a = Nx.sub dw_a (Nx.mul ii_a (Vec2.cross r1 impulse_tangent)) in
  let dw_b = Nx.add dw_b (Nx.mul ii_b (Vec2.cross r2 impulse_tangent)) in
  (* A static pair, an inactive shape or a slot that does not touch resolves
     nothing and drops its accumulators, which is how a contact that stops
     touching forgets its impulse. *)
  let resolve =
    Vec2.indicator
      delta_normal
      (Nx.logical_and
         (Nx.not_equal_s (Nx.add im_a im_b) 0.)
         (Nx.logical_and
            (Nx.not_equal_s m.active 0.)
            (Nx.logical_and (Nx.not_equal_s active_a 0.) (Nx.not_equal_s active_b 0.))))
  in
  let keep x = Nx.mul x resolve in
  let keep_vector x = Nx.mul x (Nx.unsqueeze ~axes:[ -1 ] resolve) in
  ( keep_vector dv_a
  , keep_vector dv_b
  , keep dw_a
  , keep dw_b
  , keep new_acc_normal
  , keep new_acc_tangent )

let add_velocity b ia ib dv_a dv_b dw_a dw_b =
  { b with
    velocity = add_rows ib dv_b (add_rows ia dv_a b.velocity)
  ; angular_velocity = add_rows ib dw_b (add_rows ia dw_a b.angular_velocity)
  }

(* One manifold slot of one pair type, sliced the way §6.3 slices it:
   [ordering = argsort active] ascending, cut into strided slices of [batch]
   lanes, each slice solved block-Jacobi and the slices run in order, so an
   impulse reaches the next slice.

   The slices are a scan, not a host loop: the batch count is static but the
   *lane contents* are data ([argsort]), so the slice is a gather along the
   grid's second axis and the trip's index is the row. The two polygon slots
   stay unrolled, because they are manifold slots of one pair and a shape, not
   a trip. *)
let sweep_pair physics ~batch b ~pairing ~kind (m : ('s, 'd) Contact.Manifold.m) ~slot =
  let ia_pairs, ib_pairs = pair_positions pairing kind in
  let lanes = (Nx.shape m.penetration).(0) in
  if lanes = 0
  then b, m
  else (
    let ia = Vec2.int32_const ~like:b.position ia_pairs
    and ib = Vec2.int32_const ~like:b.position ib_pairs in
    (* Every manifold array carries the slot axis, so selecting one slot
       unconditionally leaves the same ranks for a polygon pair and a circle
       pair. *)
    let at_slot v = Nx.slice [ Nx.A; Nx.I slot ] v in
    let active = at_slot m.active in
    let order = Nx.argsort active in
    let batches = (lanes + batch - 1) / batch in
    let flat = Nx.pad [| 0, (batches * batch) - lanes |] (-1L) order in
    let grid = Nx.transpose (Nx.reshape [| batches; batch |] flat) in
    let step (b, (m : ('s, 'd) Contact.Manifold.m)) s =
      let lane = Nx.reshape [| batch |] (Nx.take ~axis:1 (Nx.reshape [| 1 |] s) grid) in
      let take v = Nx.take ~axis:0 lane (at_slot v) in
      let view =
        { Contact.Manifold.normal = take m.normal
        ; penetration = take m.penetration
        ; point = take m.point
        ; active = take m.active
        ; acc_normal = take m.acc_normal
        ; acc_tangent = take m.acc_tangent
        ; restitution_target = take m.restitution_target
        }
      in
      let at x = Nx.take ~axis:0 lane x in
      let dv_a, dv_b, dw_a, dw_b, new_acc_n, new_acc_t =
        solve_contact physics b (at ia) (at ib) view
      in
      let b = add_velocity b (at ia) (at ib) dv_a dv_b dw_a dw_b in
      let write total value =
        Nx.set
          [ Nx.A; Nx.I slot ]
          (add_rows ~combine:Nx.Set lane value (at_slot total))
          total
      in
      ( b
      , { m with
          acc_normal = write m.acc_normal new_acc_n
        ; acc_tangent = write m.acc_tangent new_acc_t
        } )
    in
    let steps = Nx.arange_at (Nx.beside b.position) Nx.int64 0 batches 1 in
    let (b, m), () =
      Rune.scan
        (Nx.Ptree.pair (bodies_ptree ()) (Contact.Manifold.ptree ()))
        Nx.Ptree.tensor
        Nx.Ptree.unit
        (fun carry (s : 'd Nx.int64_t) -> step carry s, ())
        ~init:(b, m)
        steps
    in
    b, m)

(* {1 Joints} *)

(* One joint slot, sequentially: the linear row, then the angular row, then the
   cached world position and the accumulators. A one-lane batch keeps the same
   shapes as a contact row, so one gather-and-scatter vocabulary serves both.
   The slot is a tensor — inside a scan it is the trip's row — so every read of
   the joint arrays is a gather. *)
let solve_joint physics b (joint : ('s, 'd) Joint.j) (j : 'd Nx.int64_t) =
  let a, c = indices j joint in
  let pos_a = take_rows a b.position
  and pos_b = take_rows c b.position
  and rot_a = take_rows a b.rotation
  and rot_b = take_rows c b.rotation
  and vel_a = take_rows a b.velocity
  and vel_b = take_rows c b.velocity
  and ang_a = take_rows a b.angular_velocity
  and ang_b = take_rows c b.angular_velocity
  and im_a = take_rows a b.inverse_mass
  and im_b = take_rows c b.inverse_mass
  and ii_a = take_rows a b.inverse_inertia
  and ii_b = take_rows c b.inverse_inertia
  and active_a = take_rows a b.active
  and active_b = take_rows c b.active in
  let ra = Vec2.rot rot_a (at j joint.a_position)
  and rb = Vec2.rot rot_b (at j joint.b_position) in
  let point_a = Nx.add pos_a ra
  and point_b = Nx.add pos_b rb in
  let out_mass x = Nx.unsqueeze ~axes:[ -1 ] (Vec2.zero_to_one x) in
  let weight =
    Nx.add
      (Nx.div (Nx.ones_like (out_mass im_a)) (out_mass im_a))
      (Nx.div (Nx.ones_like (out_mass im_b)) (out_mass im_b))
  in
  let joint_point =
    let weighted =
      Nx.div
        (Nx.add (Nx.div point_a (out_mass im_a)) (Nx.div point_b (out_mass im_b)))
        weight
    in
    Nx.where (Nx.equal_s im_a 0.) point_a (Nx.where (Nx.equal_s im_b 0.) point_b weighted)
  in
  let active = at j joint.active in
  let resolve =
    Vec2.indicator
      active
      (Nx.logical_and
         (Nx.not_equal_s (Nx.add im_a im_b) 0.)
         (Nx.logical_and
            (Nx.not_equal_s active_a 0.)
            (Nx.logical_and (Nx.not_equal_s active_b 0.) (Nx.not_equal_s active 0.))))
  in
  (* The linear row: the reference adds the position error to the *unnormalised*
     relative velocity and divides by an effective mass built from the direction
     of that velocity, which is why the impulse is a vector and the row is not a
     textbook point constraint. *)
  let velocity_at vel ang r = Nx.add vel (Vec2.sv_cross ang r) in
  let relative =
    Nx.sub
      (velocity_at vel_b ang_b (Nx.sub joint_point pos_b))
      (velocity_at vel_a ang_a (Nx.sub joint_point pos_a))
  in
  let direction = Vec2.normalize relative in
  let sum_inverse_mass = Vec2.zero_to_one (Nx.add im_a im_b) in
  let row_mass =
    Nx.add
      (Nx.add sum_inverse_mass (Nx.mul (Nx.square (Vec2.cross ra direction)) ii_a))
      (Nx.mul (Nx.square (Vec2.cross rb direction)) ii_b)
  in
  let error = Nx.sub point_b point_a in
  let impulse =
    let raw =
      Nx.add relative (Nx.mul (out_mass physics.Params.Physics.baumgarte_joint_v) error)
    in
    Nx.mul
      (Nx.div raw (out_mass (Vec2.zero_to_one row_mass)))
      physics.Params.Physics.joint_stiffness
  in
  let dv_a = Nx.mul (out_mass im_a) impulse in
  let dv_b = Nx.mul (out_mass im_b) (Nx.neg impulse) in
  let dw_a = Nx.mul ii_a (Vec2.cross ra impulse) in
  let dw_b = Nx.mul ii_b (Nx.neg (Vec2.cross rb impulse)) in
  (* The angular row: a fixed joint holds the relative angle, a limited one
     pushes only while the angle is outside its range and the relative spin
     points the same way. *)
  let rotation = at j joint.rotation in
  let relative_rotation = Nx.sub (Nx.sub rot_b rot_a) rotation in
  let target =
    Nx.minimum
      (Nx.maximum relative_rotation (at j joint.min_rotation))
      (at j joint.max_rotation)
  in
  let violation = Nx.sub relative_rotation target in
  let limited = at j joint.limited
  and fixed = at j joint.is_fixed in
  let raw_spin = Nx.sub (Nx.add ang_b dw_b) (Nx.add ang_a dw_a) in
  let same_sign = Nx.equal (Vec2.sign_of raw_spin) (Vec2.sign_of violation) in
  let angular_row =
    Nx.where
      (Nx.not_equal_s fixed 0.)
      (Nx.add
         raw_spin
         (Nx.mul
            (Nx.mul relative_rotation fixed)
            physics.Params.Physics.baumgarte_fixed_joint_v))
      (Nx.mul
         (Vec2.indicator violation same_sign)
         (Nx.add
            raw_spin
            (Nx.mul
               (Nx.mul violation limited)
               physics.Params.Physics.baumgarte_joint_limit_v)))
  in
  let angular_impulse =
    Nx.div angular_row (out_mass (Vec2.zero_to_one (Nx.add ii_a ii_b)))
  in
  let angular_impulse =
    Nx.mul
      angular_impulse
      (Nx.where
         (Nx.not_equal_s fixed 0.)
         (Nx.ones_like fixed)
         (Nx.mul limited (Vec2.indicator violation (Nx.not_equal violation target))))
  in
  let dw_a = Nx.add dw_a (Nx.mul ii_a angular_impulse) in
  let dw_b = Nx.sub dw_b (Nx.mul ii_b angular_impulse) in
  (* The position correction is applied every sweep, which is the asymmetry
     against contacts that the module documents. *)
  let gain = physics.Params.Physics.baumgarte_joint_p in
  let shift = Nx.div error (out_mass sum_inverse_mass) in
  let dp_a = Nx.mul (Nx.mul shift (out_mass im_a)) gain
  and dp_b = Nx.neg (Nx.mul (Nx.mul shift (out_mass im_b)) gain) in
  let keep x = Nx.mul x resolve in
  let acc = at j joint.acc_impulse in
  let acc_angular = at j joint.acc_angular_impulse in
  ( keep dv_a
  , keep dv_b
  , keep dw_a
  , keep dw_b
  , keep dp_a
  , keep dp_b
  , Nx.mul joint_point resolve
  , keep (Nx.add impulse acc)
    (* The angular row divides by a [1;1] effective mass, so its impulse carries a
       trailing axis; the accumulator it lands in is [J], and the fold is here so
       that the carry the scan returns has the shapes it received. *)
  , Nx.reshape [| 1 |] (keep (Nx.mul fixed (Nx.add angular_impulse acc_angular))) )

(* One joint's deltas landed on the carry: two body rows, and the joint's
   cached point and accumulators. The slot is data, so the writes are scatters;
   a scan writes each slot once, which is why [Set] is enough. *)
let solve_slot physics (b : ('s, 'd) b) (joint : ('s, 'd) Joint.j) (j : 'd Nx.int64_t) =
  let a, c = indices j joint in
  let dv_a, dv_b, dw_a, dw_b, dp_a, dp_b, point, acc, acc_angular =
    solve_joint physics b joint j
  in
  (* The one-lane batch's angular delta is [1;1]; the velocity array it lands
     in has no trailing axis, so it folds to [1] first. *)
  let dw_a = Nx.reshape [| 1 |] dw_a
  and dw_b = Nx.reshape [| 1 |] dw_b in
  (* [take] reads a slot with an [int64] gather and [scatter_rows] writes one
     with an [int32] index: the cast is the only place the two meet. *)
  let slot = Nx.cast Nx.int32 (Nx.reshape [| 1 |] j) in
  let write value total = Vec2.scatter_rows ~combine:Nx.Set slot value total in
  ( { b with
      position = add_rows c dp_b (add_rows a dp_a b.position)
    ; velocity = add_rows c dv_b (add_rows a dv_a b.velocity)
    ; angular_velocity = add_rows c dw_b (add_rows a dw_a b.angular_velocity)
    }
  , { joint with
      Joint.global_position = write point joint.Joint.global_position
    ; acc_impulse = write acc joint.Joint.acc_impulse
    ; acc_angular_impulse = write acc_angular joint.Joint.acc_angular_impulse
    } )

let joints physics t =
  let count = (Nx.shape t.State.joint.a_index).(0) in
  if count = 0
  then t
  else (
    (* One scan trip per joint slot, in slot order: Gauss-Seidel over the
       joints is behaviour, and a fold in order is that order. The carry is the
       combined bodies and the joint record, so the two containers are combined
       once for the pass and split once at the end. *)
    let slots = Nx.arange_at (Nx.beside t.joint.a_index) Nx.int64 0 count 1 in
    let (b, joint), () =
      Rune.scan
        (Nx.Ptree.pair (bodies_ptree ()) (Joint.ptree ()))
        Nx.Ptree.tensor
        Nx.Ptree.unit
        (fun (b, joint) (j : 'd Nx.int64_t) -> solve_slot physics b joint j, ())
        ~init:(combine t, t.joint)
        slots
    in
    split b { t with joint })

let contacts ~pairing ~batch physics t =
  let m = t.State.contact in
  let b = ref (combine t) in
  let step kind manifold ~slot =
    let b', m' = sweep_pair physics ~batch !b ~pairing ~kind manifold ~slot in
    b := b';
    m'
  in
  let polygon_polygon =
    let m = step `Polygon_polygon m.Contact.polygon_polygon ~slot:0 in
    step `Polygon_polygon m ~slot:1
  in
  let circle_polygon = step `Circle_polygon m.Contact.circle_polygon ~slot:0 in
  let circle_circle = step `Circle_circle m.Contact.circle_circle ~slot:0 in
  let contact = { Contact.polygon_polygon; circle_polygon; circle_circle } in
  split !b { t with State.contact }

(* The sweeps are a [Rune.scan] rather than a host loop, so the graph holds one
   sweep and the compiled program iterates it: the iteration count multiplies
   the program's *nodes* no longer, only its trip count. The sweep order is
   unchanged — Gauss-Seidel is sequential by definition, and a scan is a fold
   in order — which is why this changes the graph and not the physics.

   [scan] wants at least one array of rows and there is nothing per sweep to
   read, so the rows are a zero vector of the loop's length and the body
   ignores it. The step returns [unit] outputs: nothing is stacked, and the
   final carry is the whole result. *)
let iterate ~iterations ~pairing ~batch physics t =
  let rows =
    Nx.place
      (Nx.beside t.State.gravity)
      (Nx.zeros (Nx.dtype t.State.gravity) [| iterations |])
  in
  let carry, () =
    Rune.scan
      (State.ptree ())
      Nx.Ptree.tensor
      Nx.Ptree.unit
      (fun state (_ : (float, 's, 'd) Nx.t) ->
         let state = joints physics state in
         contacts ~pairing ~batch physics state, ())
      ~init:t
      rows
  in
  carry

(* {1 Warm starting} *)

(* The impulse the previous step left in a manifold slot, applied to both
   bodies at the contact point. A polygon pair carries two slots and both are
   applied, which is the "twice the polygon-pair impulse" of the step order. *)
let warm_contact b ~pairing ~kind (m : ('s, 'd) Contact.Manifold.m) =
  let ia_pairs, ib_pairs = pair_positions pairing kind in
  if Array.length ia_pairs = 0
  then b
  else (
    let ia = Vec2.int32_const ~like:b.position ia_pairs
    and ib = Vec2.int32_const ~like:b.position ib_pairs in
    let pos_a = take_rows ia b.position
    and pos_b = take_rows ib b.position
    and im_a = take_rows ia b.inverse_mass
    and im_b = take_rows ib b.inverse_mass
    and ii_a = take_rows ia b.inverse_inertia
    and ii_b = take_rows ib b.inverse_inertia
    and active_a = take_rows ia b.active
    and active_b = take_rows ib b.active in
    let point = m.point in
    let normal = m.normal in
    (* The manifold arrays always carry the slot axis, so a per-pair quantity
       lifts over it with one [unsqueeze] and a per-slot scalar lifts once more
       to meet the component axis. *)
    let lift x = Nx.unsqueeze ~axes:[ 1 ] x in
    let last x = Nx.unsqueeze ~axes:[ -1 ] x in
    let lift2 x = last (lift x) in
    let tangent = Vec2.vs_cross normal (Nx.ones_like (Vec2.x normal)) in
    let impulse =
      Nx.add (Nx.mul (last m.acc_normal) normal) (Nx.mul (last m.acc_tangent) tangent)
    in
    let r1 = Nx.sub point (lift pos_a)
    and r2 = Nx.sub point (lift pos_b) in
    let resolve =
      let per_pair =
        Nx.mul
          (lift
             (Nx.mul
                (Vec2.indicator active_a (Nx.not_equal_s (Nx.add im_a im_b) 0.))
                (Nx.mul active_a active_b)))
          m.active
      in
      last per_pair
    in
    let mask x = Nx.mul x resolve in
    let dv_a = mask (Nx.mul (lift2 im_a) (Nx.neg impulse)) in
    let dv_b = mask (Nx.mul (lift2 im_b) impulse) in
    let dw_a = mask (Nx.mul (lift2 ii_a) (last (Vec2.cross r1 impulse))) in
    let dw_b = mask (Nx.mul (lift2 ii_b) (last (Vec2.cross r2 impulse))) in
    (* A pair's two manifolds are two impulses on the same two bodies, so the
       slot axis folds before the scatter. *)
    let pairs = Array.length ia_pairs in
    let total rows x = Nx.reshape [| pairs; rows |] (Nx.sum ~axes:[ 1 ] x) in
    let total_scalar x = Nx.reshape [| pairs |] (Nx.sum ~axes:[ 1 ] x) in
    let dv_a = total 2 dv_a
    and dv_b = total 2 dv_b
    and dw_a = total_scalar dw_a
    and dw_b = total_scalar dw_b in
    { b with
      velocity = add_rows ib dv_b (add_rows ia dv_a b.velocity)
    ; angular_velocity = add_rows ib dw_b (add_rows ia dw_a b.angular_velocity)
    })

let warm_joint b (joint : ('s, 'd) Joint.j) =
  let count = (Nx.shape joint.a_index).(0) in
  if count = 0
  then b
  else (
    let ia = joint.a_index
    and ib = joint.b_index in
    let pos_a = take_rows ia b.position
    and pos_b = take_rows ib b.position
    and rot_a = take_rows ia b.rotation
    and rot_b = take_rows ib b.rotation
    and im_a = take_rows ia b.inverse_mass
    and im_b = take_rows ib b.inverse_mass
    and ii_a = take_rows ia b.inverse_inertia
    and ii_b = take_rows ib b.inverse_inertia
    and active_a = take_rows ia b.active
    and active_b = take_rows ib b.active in
    ignore pos_a;
    ignore pos_b;
    let ra = Vec2.rot rot_a joint.a_position
    and rb = Vec2.rot rot_b joint.b_position in
    let impulse = joint.acc_impulse in
    let resolve =
      Nx.mul
        joint.active
        (Nx.mul
           (Vec2.indicator joint.active (Nx.not_equal_s (Nx.add im_a im_b) 0.))
           (Nx.mul active_a active_b))
    in
    let mask x = Nx.mul x resolve in
    let mask_vector x = Nx.mul x (Nx.unsqueeze ~axes:[ -1 ] resolve) in
    let dv_a = mask_vector (Nx.mul (Nx.unsqueeze ~axes:[ -1 ] im_a) impulse) in
    let dv_b = mask_vector (Nx.mul (Nx.unsqueeze ~axes:[ -1 ] im_b) (Nx.neg impulse)) in
    let dw_a =
      mask
        (Nx.add
           (Nx.mul ii_a (Vec2.cross ra impulse))
           (Nx.mul ii_a joint.acc_angular_impulse))
    in
    let dw_b =
      mask
        (Nx.neg
           (Nx.add
              (Nx.mul ii_b (Vec2.cross rb impulse))
              (Nx.mul ii_b joint.acc_angular_impulse)))
    in
    { b with
      velocity = add_rows ib dv_b (add_rows ia dv_a b.velocity)
    ; angular_velocity = add_rows ib dw_b (add_rows ia dw_a b.angular_velocity)
    })

let warm_start ~pairing t =
  let b = combine t in
  let b = warm_contact b ~pairing ~kind:`Polygon_polygon t.contact.polygon_polygon in
  let b = warm_contact b ~pairing ~kind:`Circle_polygon t.contact.circle_polygon in
  let b = warm_contact b ~pairing ~kind:`Circle_circle t.contact.circle_circle in
  let b = warm_joint b t.joint in
  split b t

let apply_impulses ~pairing t =
  let b = combine t in
  let b = warm_contact b ~pairing ~kind:`Polygon_polygon t.contact.polygon_polygon in
  let b = warm_contact b ~pairing ~kind:`Circle_polygon t.contact.circle_polygon in
  let b = warm_contact b ~pairing ~kind:`Circle_circle t.contact.circle_circle in
  let b = warm_joint b t.joint in
  split b t
