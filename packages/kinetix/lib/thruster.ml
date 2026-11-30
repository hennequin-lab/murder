(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t =
  { object_index : 'd Nx.int32_t
  ; position : 'a
  ; rotation : 'a
  ; power : 'a
  ; global_position : 'a
  ; active : 'a
  }
[@@deriving ptree]

type ('s, 'd) h = ((float, 's, 'd) Nx.t, 'd) t
type ('a, 'd) desc = ('a, 'd) t

module Desc = struct
  type ('a, 'd) t = ('a, 'd) desc

  let walk = walk
end

let create dt ~num =
  { object_index = Nx.zeros Nx.int32 [| num |]
  ; position = Nx.zeros dt [| num; 2 |]
  ; rotation = Nx.zeros dt [| num |]
  ; power = Nx.ones dt [| num |]
  ; global_position = Nx.zeros dt [| num; 2 |]
  ; active = Nx.zeros dt [| num |]
  }

let cast dt (t : ('s, 'd) h) =
  { object_index = t.object_index
  ; position = Nx.cast dt t.position
  ; rotation = Nx.cast dt t.rotation
  ; power = Nx.cast dt t.power
  ; global_position = Nx.cast dt t.global_position
  ; active = Nx.cast dt t.active
  }

let place : type s e dev. e Nx.Placement.t -> (s, dev) h -> (s, e) h =
  fun p x -> Nx.Ptree.place (module Desc) p x

let num_slots (t : ('s, 'd) h) = (Nx.shape t.object_index).(0)
