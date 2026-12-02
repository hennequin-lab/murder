(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Two-dimensional vector algebra on tensors.

    Every geometric quantity in a world is a pair of floats: a position, a
    velocity, a vertex, a normal, an attach point, a contact point. They are
    stored with the two components on the **last** axis and any number of axes
    in front of it — a body array is [[n; 2]], a polygon's vertices are
    [[n; max_vertices; 2]], a batch adds an axis in front of that — so one
    family of functions serves an unbatched slot, an array of slots and a batch
    of worlds.

    An angle is a scalar per entity, with the entity axes of the vectors it
    acts on but without the last axis: a body array's rotation is [[n]], a
    [[n; m; 2]] vector array rotates by an [[n; m]] angle array. The functions
    below do not reshape anything; a caller that has a [[n]] angle for an
    [[n; 2]] vector passes it as it is, and broadcasting does the rest.

    The conventions are Jax2D's and they are load-bearing:

    - the rotation matrix is [{v rmat θ = [[cos θ; -sin θ]; [sin θ; cos θ]]}]
      and it is never simplified, so a quarter turn keeps the reference's
      [cos (π/2) = -4.3711388e-08];
    - [sv_cross ω r = (-ω r_y, ω r_x)] is the velocity of a point at offset
      [r] on a body spinning at [ω], and [vs_cross n 1 = (n_y, -n_x)] is a
      normal turned by a quarter turn;
    - the two-dimensional cross product is the scalar
      [u_x v_y - u_y v_x]. *)

(** The type for a tensor of floats whose components are on the last axis. *)
type ('s, 'd) v = (float, 's, 'd) Nx.t

(** [x v] and [y v] are the two components, without the last axis. *)
val x : ('s, 'd) v -> ('s, 'd) v

(** [x v] and [y v] are the two components, without the last axis. *)
val y : ('s, 'd) v -> ('s, 'd) v

(** [of_xy x y] is the vector array [(x, y)], the inverse of {!x} and {!y}. *)
val of_xy : ('s, 'd) v -> ('s, 'd) v -> ('s, 'd) v

(** [cross u v] is [u_x v_y - u_y v_x], the scalar cross product. *)
val cross : ('s, 'd) v -> ('s, 'd) v -> ('s, 'd) v

(** [sv_cross w r] is [(-w r_y, w r_x)], the point velocity of a body whose
    angular velocity is [w] at the world offset [r]. *)
val sv_cross : ('s, 'd) v -> ('s, 'd) v -> ('s, 'd) v

(** [vs_cross v w] is [(w v_y, -w v_x)], a vector turned by a quarter turn and
    scaled: it is the tangent a contact with normal [v] solves along. *)
val vs_cross : ('s, 'd) v -> ('s, 'd) v -> ('s, 'd) v

(** [rot angle v] is [rmat angle · v], the vector in world coordinates. *)
val rot : ('s, 'd) v -> ('s, 'd) v -> ('s, 'd) v

(** [rot_t angle v] is [rmat angleᵀ · v], the vector in the frame the angle
    describes. *)
val rot_t : ('s, 'd) v -> ('s, 'd) v -> ('s, 'd) v

(** [squared_norm v] is [v_x² + v_y²]. *)
val squared_norm : ('s, 'd) v -> ('s, 'd) v

(** [hypot a b] is [sqrt (a² + b²)], broadcasting [a] and [b], and [0.] at
    [(0, 0)] with zero derivative there so a zero-length offset or a pixel on a
    disc's centre never divides by [sqrt 0] in forward or reverse mode. *)
val hypot : ('s, 'd) v -> ('s, 'd) v -> ('s, 'd) v

(** [norm v] is [sqrt (squared_norm v)], and [0.] with zero derivative at the
    origin. *)
val norm : ('s, 'd) v -> ('s, 'd) v

(** [normalize_eps] is [1e-6], the floor that regularises {!normalize} inside
    the ball [|v| < normalize_eps]: below it the denominator is held at
    [normalize_eps] so a joint at rest has a bounded, linear derivative
    [(1 / normalize_eps) I], and from [normalize_eps] on {!normalize} is exact
    to the last bit. *)
val normalize_eps : float

(** [normalize v] is [v / max (norm v, normalize_eps)], the unit vector along
    [v] for [|v| >= normalize_eps] and [v / normalize_eps] inside that ball
    ([(0, 0)] at the origin). *)
val normalize : ('s, 'd) v -> ('s, 'd) v

(** [zero_to_one x] is [x] where it is not zero and [1] where it is.

    It is the guard the reference puts in front of every division whose
    denominator can vanish, and it is not a tolerance: a zero denominator has
    to give a finite value, because a NaN here would reach an [argmin] or a
    [min] downstream and turn a whole batch into garbage. *)
val zero_to_one : ('s, 'd) v -> ('s, 'd) v

(** [clip ~lo ~hi x] is [x] clamped into [[lo; hi]]. Both bounds are floats,
    because every clamp in the engine has constant bounds. *)
val clip : lo:float -> hi:float -> ('s, 'd) v -> ('s, 'd) v

(** [sign_of x] is [-1], [0] or [1] by [x]'s sign. It is the reference's
    [sign], whose [sign 0 = 0] decides several gates. *)
val sign_of : ('s, 'd) v -> ('s, 'd) v

(** [zeros ~like shape] is zeros of [shape] at [like]'s dtype and device, and
    [ones ~like shape] is ones. [like] carries the dtype and the placement and
    nothing else: its shape is not read, so the template may be any tensor of
    the world.

    It exists because {!Nx.zeros} makes a host array, and a host array inside a
    traced program pins the whole computation to the host. *)
val zeros : like:('s, 'd) v -> int array -> ('s, 'd) v

(** [zeros ~like shape] is zeros of [shape] at [like]'s dtype and device, and
    [ones ~like shape] is ones. [like] carries the dtype and the placement and
    nothing else: its shape is not read, so the template may be any tensor of
    the world.

    It exists because {!Nx.zeros} makes a host array, and a host array inside a
    traced program pins the whole computation to the host. *)
val ones : like:('s, 'd) v -> int array -> ('s, 'd) v

(** [gather_rows positions x] is [x]'s rows at [positions], a gather along axis
    0; a position outside [x]'s rows reads zeros, which is what makes a padding
    lane of a sweep harmless. *)
val gather_rows : 'd Nx.int32_t -> ('s, 'd) v -> ('s, 'd) v

(** [scatter_rows ~combine positions values target] is [target] with [values]'
    rows combined into it at [positions] (add by default), [positions] carrying
    one index per leading row and the remaining axes broadcast. A position
    outside [target]'s rows writes nothing. *)
val scatter_rows
  :  ?combine:Nx.combine
  -> 'd Nx.int32_t
  -> ('s, 'd) v
  -> ('s, 'd) v
  -> ('s, 'd) v

(** [int32_const ~like values] is the index array [values] as an int32 tensor
    at [like]'s device. The pair tables and the one-hot tables are constants of
    a capacity, so they are built once per trace rather than read per step. *)
val int32_const : like:('s, 'd) v -> int array -> 'd Nx.int32_t

(** [indicator like b] is [1.] where the boolean [b] holds and [0.] elsewhere,
    at [like]'s dtype: the reference multiplies by a boolean mask, and a flag
    in this package is a float that survives {!Nx.cast}. *)
val indicator : ('s, 'd) v -> 'd Nx.bool_t -> ('s, 'd) v
