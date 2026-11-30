(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('s, 'd) v = (float, 's, 'd) Nx.t

(* The component axis is the last one, so the index list is one [A] per axis in
   front of it. The rank is static, which is what makes this a view rather than
   a copy. *)
let comp i v =
  let rank = Nx.ndim v in
  let axes = List.init (rank - 1) (fun _ -> Nx.A) in
  Nx.slice (axes @ [ Nx.I i ]) v

let x v = comp 0 v
let y v = comp 1 v
let of_xy a b = Nx.stack ~axis:(-1) [ a; b ]
let cross u v = Nx.sub (Nx.mul (x u) (y v)) (Nx.mul (y u) (x v))
let sv_cross w r = of_xy (Nx.mul (Nx.neg w) (y r)) (Nx.mul w (x r))
let vs_cross v w = of_xy (Nx.mul w (y v)) (Nx.mul (Nx.neg w) (x v))

let rot angle v =
  let c = Nx.cos angle
  and s = Nx.sin angle in
  let vx = x v
  and vy = y v in
  of_xy (Nx.sub (Nx.mul c vx) (Nx.mul s vy)) (Nx.add (Nx.mul s vx) (Nx.mul c vy))

let rot_t angle v =
  let c = Nx.cos angle
  and s = Nx.sin angle in
  let vx = x v
  and vy = y v in
  of_xy (Nx.add (Nx.mul c vx) (Nx.mul s vy)) (Nx.sub (Nx.mul c vy) (Nx.mul s vx))

let zero_to_one x = Nx.where (Nx.equal_s x 0.) (Nx.ones_like x) x
let squared_norm v = Nx.sum ~axes:[ -1 ] (Nx.square v)
let norm v = Nx.sqrt (squared_norm v)

let normalize v =
  let n = norm v in
  Nx.div v (Nx.unsqueeze ~axes:[ -1 ] (zero_to_one n))

let clip ~lo ~hi x = Nx.clamp ~min:lo ~max:hi x
let sign_of = Nx.sign
let indicator like b = Nx.cast (Nx.dtype like) b

(* Building a value at another value's dtype and device: [Nx.zeros] and
   [Nx.create] make host arrays, and a host array in a traced program pins the
   whole computation to the host. *)
let zeros ~like shape = Nx.place (Nx.beside like) (Nx.zeros (Nx.dtype like) shape)
let ones ~like shape = Nx.place (Nx.beside like) (Nx.ones (Nx.dtype like) shape)
let gather_rows positions x = Nx.take ~axis:0 (Nx.cast Nx.int64 positions) x

let scatter_rows ?(combine = Nx.Add) positions values target =
  let rank = Nx.ndim values in
  let index = Nx.cast Nx.int64 positions in
  let index =
    if rank = 1
    then index
    else (
      let axes = List.init (rank - 1) (fun i -> i + 1) in
      Nx.broadcast_to (Nx.shape values) (Nx.unsqueeze ~axes index))
  in
  Nx.scatter ~combine ~axis:0 index values target

let int32_const ~like values =
  Nx.place
    (Nx.placement like)
    (Nx.create Nx.int32 [| Array.length values |] (Array.map Int32.of_int values))
