(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t =
  { a_index : 'd Nx.int32_t
  ; b_index : 'd Nx.int32_t
  ; a_position : 'a
  ; b_position : 'a
  ; global_position : 'a
  ; active : 'a
  ; acc_impulse : 'a
  ; acc_angular_impulse : 'a
  ; motor_speed : 'a
  ; motor_power : 'a
  ; motor_on : 'a
  ; limited : 'a
  ; min_rotation : 'a
  ; max_rotation : 'a
  ; is_fixed : 'a
  ; rotation : 'a
  }
[@@deriving ptree]

type ('s, 'd) j = ((float, 's, 'd) Nx.t, 'd) t
type ('a, 'd) desc = ('a, 'd) t

module Desc = struct
  type ('a, 'd) t = ('a, 'd) desc

  let walk = walk
end

let create dt ~num =
  { a_index = Nx.zeros Nx.int32 [| num |]
  ; b_index = Nx.zeros Nx.int32 [| num |]
  ; a_position = Nx.zeros dt [| num; 2 |]
  ; b_position = Nx.zeros dt [| num; 2 |]
  ; global_position = Nx.zeros dt [| num; 2 |]
  ; active = Nx.zeros dt [| num |]
  ; acc_impulse = Nx.zeros dt [| num; 2 |]
  ; acc_angular_impulse = Nx.zeros dt [| num |]
  ; motor_speed = Nx.ones dt [| num |]
  ; motor_power = Nx.ones dt [| num |]
  ; motor_on = Nx.zeros dt [| num |]
  ; limited = Nx.zeros dt [| num |]
  ; min_rotation = Nx.zeros dt [| num |]
  ; max_rotation = Nx.zeros dt [| num |]
  ; is_fixed = Nx.zeros dt [| num |]
  ; rotation = Nx.zeros dt [| num |]
  }

let cast dt (t : ('s, 'd) j) =
  { a_index = t.a_index
  ; b_index = t.b_index
  ; a_position = Nx.cast dt t.a_position
  ; b_position = Nx.cast dt t.b_position
  ; global_position = Nx.cast dt t.global_position
  ; active = Nx.cast dt t.active
  ; acc_impulse = Nx.cast dt t.acc_impulse
  ; acc_angular_impulse = Nx.cast dt t.acc_angular_impulse
  ; motor_speed = Nx.cast dt t.motor_speed
  ; motor_power = Nx.cast dt t.motor_power
  ; motor_on = Nx.cast dt t.motor_on
  ; limited = Nx.cast dt t.limited
  ; min_rotation = Nx.cast dt t.min_rotation
  ; max_rotation = Nx.cast dt t.max_rotation
  ; is_fixed = Nx.cast dt t.is_fixed
  ; rotation = Nx.cast dt t.rotation
  }

let place : type s e dev. e Nx.Placement.t -> (s, dev) j -> (s, e) j =
  fun p x -> Nx.Ptree.place (module Desc) p x

let ptree () = Nx.Ptree.instantiate (module Desc)
let num_slots (t : ('s, 'd) j) = (Nx.shape t.a_index).(0)
