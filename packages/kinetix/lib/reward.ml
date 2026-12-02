(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t =
  { solved : 'a
  ; distance : 'a
  }
[@@deriving ptree]

type ('s, 'd) i = ((float, 's, 'd) Nx.t, 'd) t
type ('a, 'd) desc = ('a, 'd) t

module Desc = struct
  type ('a, 'd) t = ('a, 'd) desc

  let walk = walk
end

let ptree () = Nx.Ptree.instantiate (module Desc)
let take_index index x = Nx.take ~axis:0 (Nx.cast Nx.int64 index) x
let index_column ~like pairs column = Vec2.int32_const ~like (Array.map column pairs)

let resolve_pairing pairing spec =
  match pairing with
  | Some p -> p
  | None -> Pairing.create spec

(* [counts ~pairing t] is [(goal, hazard, distance)] of the contacts [t]
   records: the number of active manifolds whose roles multiply to 2 and to 3,
   and the summed centroid distance of the role-product-2 pairs. An inactive
   shape has role zero, so a slot that is not in the world never scores. *)
let counts ~pairing (t : ('s, 'd) State.s) =
  let dt = Nx.dtype t.State.gravity in
  let zero = Nx.zeros_like t.last_distance in
  let roles =
    Nx.concatenate
      ~axis:0
      [ Nx.mul (Nx.cast dt t.role.polygon) t.polygon.active
      ; Nx.mul (Nx.cast dt t.role.circle) t.circle.active
      ]
  in
  let position = Nx.concatenate ~axis:0 [ t.polygon.position; t.circle.position ] in
  (* A polygon pair carries two manifolds and scores once: the reward is per
     contact, not per manifold point, so the pair's flag is the maximum of its
     slots'. *)
  let one kind (manifold : ('s, 'd) Contact.Manifold.m) (goal, hazard, distance) =
    let pairs = Pairing.shape_indices pairing kind in
    if Array.length pairs = 0
    then goal, hazard, distance
    else (
      let ia = index_column ~like:t.gravity pairs fst
      and ib = index_column ~like:t.gravity pairs snd in
      let product = Nx.mul (take_index ia roles) (take_index ib roles) in
      let is_goal = Vec2.indicator product (Nx.equal_s product 2.) in
      let is_hazard = Vec2.indicator product (Nx.equal_s product 3.) in
      (* Every manifold carries a slot axis ([num_pairs; slots], with [slots] = 2
         for polygon pairs and [1] for circle pairs); [max ~axes:[ 1 ]] drops it
         so [active] is [num_pairs] and never outer-products against [is_goal]. *)
      let active = Nx.max ~axes:[ 1 ] manifold.active in
      let separation =
        Vec2.norm (Nx.sub (take_index ia position) (take_index ib position))
      in
      ( Nx.add goal (Nx.sum (Nx.mul is_goal active))
      , Nx.add hazard (Nx.sum (Nx.mul is_hazard active))
      , Nx.add distance (Nx.sum (Nx.mul is_goal separation)) ))
  in
  let goal, hazard, distance =
    one `Polygon_polygon t.contact.polygon_polygon (zero, zero, zero)
  in
  let goal, hazard, distance =
    one `Circle_polygon t.contact.circle_polygon (goal, hazard, distance)
  in
  one `Circle_circle t.contact.circle_circle (goal, hazard, distance)

let sparse_of ~goal ~hazard =
  Nx.where
    (Nx.greater_s hazard 0.)
    (Nx.full_like goal (-1.))
    (Vec2.indicator goal (Nx.greater_s goal 0.))

let info_of ~goal ~distance =
  { solved = Vec2.indicator goal (Nx.greater_s goal 0.); distance }

let sparse_and_info ?pairing spec t =
  let pairing = resolve_pairing pairing spec in
  let goal, hazard, distance = counts ~pairing t in
  sparse_of ~goal ~hazard, info_of ~goal ~distance

let info ?pairing spec t =
  let pairing = resolve_pairing pairing spec in
  let goal, _, distance = counts ~pairing t in
  info_of ~goal ~distance

let sparse ?pairing spec t =
  let pairing = resolve_pairing pairing spec in
  let goal, hazard, _ = counts ~pairing t in
  sparse_of ~goal ~hazard

let distance ?pairing spec t =
  let pairing = resolve_pairing pairing spec in
  let _, _, distance = counts ~pairing t in
  distance

let goal_offset ?pairing spec (t : ('s, 'd) State.s) =
  let pairing = resolve_pairing pairing spec in
  let dt = Nx.dtype t.State.gravity in
  let zero_vec = Nx.zeros_like t.State.gravity in
  let zero_count = Nx.zeros_like t.State.last_distance in
  let roles =
    Nx.concatenate
      ~axis:0
      [ Nx.mul (Nx.cast dt t.role.polygon) t.polygon.active
      ; Nx.mul (Nx.cast dt t.role.circle) t.circle.active
      ]
  in
  let position = Nx.concatenate ~axis:0 [ t.polygon.position; t.circle.position ] in
  let one kind (offset_sum, pair_count) =
    let pairs = Pairing.shape_indices pairing kind in
    if Array.length pairs = 0
    then offset_sum, pair_count
    else (
      let ia = index_column ~like:t.gravity pairs fst
      and ib = index_column ~like:t.gravity pairs snd in
      let role_a = take_index ia roles
      and role_b = take_index ib roles in
      let product = Nx.mul role_a role_b in
      let is_goal = Vec2.indicator product (Nx.equal_s product 2.) in
      (* Orient every active goal pair from goal (role 2) toward agent (role 1)
         regardless of slot order in the pair table. *)
      let sign =
        Nx.where (Nx.equal_s role_a 1.) (Nx.ones_like role_a) (Nx.full_like role_a (-1.))
      in
      let weight = Nx.unsqueeze ~axes:[ -1 ] (Nx.mul is_goal sign) in
      let delta =
        Nx.mul (Nx.sub (take_index ia position) (take_index ib position)) weight
      in
      Nx.add offset_sum (Nx.sum ~axes:[ 0 ] delta), Nx.add pair_count (Nx.sum is_goal))
  in
  let total, count = one `Polygon_polygon (zero_vec, zero_count) in
  let total, count = one `Circle_polygon (total, count) in
  let total, count = one `Circle_circle (total, count) in
  Nx.div total (Nx.unsqueeze ~axes:[ -1 ] (Vec2.zero_to_one count))

let dense params ~last info =
  let scale = params.Params.task.Params.Task.dense_reward_scale in
  let delta =
    Nx.nan_to_num ~nan:0. ~posinf:0. ~neginf:0. (Nx.mul (Nx.sub last info.distance) scale)
  in
  let first = Nx.equal_s last (-1.) in
  let off = Nx.equal_s scale 0. in
  Nx.where (Nx.logical_or first off) (Nx.zeros_like delta) delta

let shaped spec params ~last t info = Nx.add (sparse spec t) (dense params ~last info)

let pp ppf (i : ('s, Nx.host) i) =
  Format.fprintf ppf "solved=%g distance=%g" (Nx.item [] i.solved) (Nx.item [] i.distance)
