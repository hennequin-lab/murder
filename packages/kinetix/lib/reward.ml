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

let take_index index x = Nx.take ~axis:0 (Nx.cast Nx.int64 index) x
let index_column ~like pairs column = Vec2.int32_const ~like (Array.map column pairs)

(* [counts spec t] is [(goal, hazard, distance)] of the contacts [t] records:
   the number of active manifolds whose roles multiply to 2 and to 3, and the
   summed centroid distance of the role-product-2 pairs. An inactive shape has
   role zero, so a slot that is not in the world never scores.

   The pair tables are a constant of the capacity and {!Reward.info} is handed
   only a spec and a state, so they are rebuilt here. Under a trace that
   happens once, at tracing time; in a host loop it is 74 pairs per call, which
   is why {!Env} computes the reward from the manifold it already has. *)
let counts spec (t : ('s, 'd) State.s) =
  let pairing = Pairing.create spec in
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
  let one
        kind
        (active_of : ('s, 'd) Contact.Manifold.m -> (float, 's, 'd) Nx.t)
        (manifold : ('s, 'd) Contact.Manifold.m)
        (goal, hazard, distance)
    =
    let pairs = Pairing.shape_indices pairing kind in
    let ia = index_column ~like:t.gravity pairs fst
    and ib = index_column ~like:t.gravity pairs snd in
    let product = Nx.mul (take_index ia roles) (take_index ib roles) in
    let is_goal = Vec2.indicator product (Nx.equal_s product 2.) in
    let is_hazard = Vec2.indicator product (Nx.equal_s product 3.) in
    let active = active_of manifold in
    let separation =
      Vec2.norm (Nx.sub (take_index ia position) (take_index ib position))
    in
    ( Nx.add goal (Nx.sum (Nx.mul is_goal active))
    , Nx.add hazard (Nx.sum (Nx.mul is_hazard active))
    , Nx.add distance (Nx.sum (Nx.mul is_goal separation)) )
  in
  let goal, hazard, distance =
    one
      `Polygon_polygon
      (fun m -> Nx.max ~axes:[ 1 ] m.active)
      t.contact.polygon_polygon
      (zero, zero, zero)
  in
  let goal, hazard, distance =
    one
      `Circle_polygon
      (fun m -> m.active)
      t.contact.circle_polygon
      (goal, hazard, distance)
  in
  one `Circle_circle (fun m -> m.active) t.contact.circle_circle (goal, hazard, distance)

let info spec t =
  let goal, _, distance = counts spec t in
  { solved = Vec2.indicator goal (Nx.greater_s goal 0.); distance }

let sparse spec t =
  let goal, hazard, _ = counts spec t in
  Nx.where
    (Nx.greater_s hazard 0.)
    (Nx.full_like goal (-1.))
    (Vec2.indicator goal (Nx.greater_s goal 0.))

let distance spec t =
  let _, _, distance = counts spec t in
  distance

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
