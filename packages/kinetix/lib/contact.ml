(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Manifold = struct
  type ('a, 'd) t =
    { normal : 'a
    ; penetration : 'a
    ; point : 'a
    ; active : 'a
    ; acc_normal : 'a
    ; acc_tangent : 'a
    ; restitution_target : 'a
    }
  [@@deriving ptree]

  type ('s, 'd) m = ((float, 's, 'd) Nx.t, 'd) t
  type ('a, 'd) desc = ('a, 'd) t

  module Desc = struct
    type ('a, 'd) t = ('a, 'd) desc

    let walk = walk
  end

  let create dt ~num ~slots =
    let shape2 = [| num; slots; 2 |] in
    let shape1 = [| num; slots |] in
    { normal = Nx.zeros dt shape2
    ; penetration = Nx.zeros dt shape1
    ; point = Nx.zeros dt shape2
    ; active = Nx.zeros dt shape1
    ; acc_normal = Nx.zeros dt shape1
    ; acc_tangent = Nx.zeros dt shape1
    ; restitution_target = Nx.zeros dt shape1
    }

  let map f (t : ('a, 'd) t) =
    { normal = f t.normal
    ; penetration = f t.penetration
    ; point = f t.point
    ; active = f t.active
    ; acc_normal = f t.acc_normal
    ; acc_tangent = f t.acc_tangent
    ; restitution_target = f t.restitution_target
    }

  let cast dt = map (Nx.cast dt)

  let place : type s e dev. e Nx.Placement.t -> (s, dev) m -> (s, e) m =
    fun p x -> Nx.Ptree.place (module Desc) p x

  let num_manifolds (t : ('s, 'd) m) = (Nx.shape t.penetration).(0)
  let num_slots (t : ('s, 'd) m) = (Nx.shape t.penetration).(1)
  let ptree () = Nx.Ptree.instantiate (module Desc)
end

type ('a, 'd) t =
  { polygon_polygon : ('a, 'd) Manifold.t
  ; circle_polygon : ('a, 'd) Manifold.t
  ; circle_circle : ('a, 'd) Manifold.t
  }
[@@deriving ptree]

type ('s, 'd) c = ((float, 's, 'd) Nx.t, 'd) t
type ('a, 'd) desc = ('a, 'd) t

module Desc = struct
  type ('a, 'd) t = ('a, 'd) desc

  let walk = walk
end

let create dt spec =
  let rr, cr, cc = Spec.num_manifolds spec in
  { polygon_polygon = Manifold.create dt ~num:rr ~slots:2
  ; circle_polygon = Manifold.create dt ~num:cr ~slots:1
  ; circle_circle = Manifold.create dt ~num:cc ~slots:1
  }

let cast dt t =
  { polygon_polygon = Manifold.cast dt t.polygon_polygon
  ; circle_polygon = Manifold.cast dt t.circle_polygon
  ; circle_circle = Manifold.cast dt t.circle_circle
  }

let place : type s e dev. e Nx.Placement.t -> (s, dev) c -> (s, e) c =
  fun p x -> Nx.Ptree.place (module Desc) p x

let map f (t : ('a, 'd) t) =
  { polygon_polygon = f t.polygon_polygon
  ; circle_polygon = f t.circle_polygon
  ; circle_circle = f t.circle_circle
  }

let num_active (t : ('s, Nx.host) c) =
  let count m =
    Array.fold_left
      (fun a (x : int32) -> if x <> 0l then a + 1 else a)
      0
      (Nx.to_array (Nx.cast Nx.int32 m.Manifold.active))
  in
  count t.polygon_polygon + count t.circle_polygon + count t.circle_circle
