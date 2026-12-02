(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx
open Windtrap
open Kinetix

let f64 = float64

let check_arr ?(eps = 1e-10) ~msg expected actual =
  let actual = to_array actual in
  equal ~msg int (Array.length expected) (Array.length actual);
  Array.iteri
    (fun i e -> equal ~msg:(Printf.sprintf "%s[%d]" msg i) (float eps) e actual.(i))
    expected

let central_diff_1d ?(h = 1e-8) f x =
  let x_arr = to_array x in
  let n = Array.length x_arr in
  Array.init n (fun i ->
    let step delta =
      let copy = Array.copy x_arr in
      copy.(i) <- copy.(i) +. delta;
      item [] (f (create f64 (shape x) copy))
    in
    (step h -. step (-.h)) /. (2. *. h))

let test_norm_at_origin () =
  let v = create f64 [| 2; 2 |] [| 0.; 0.; 3.; 4. |] in
  check_arr ~msg:"norm primal" [| 0.; 5. |] (Vec2.norm v);
  let _, jvp_out = Rune.jvp' Vec2.norm v (ones_like v) in
  check_arr ~msg:"norm jvp at origin and (3,4)" [| 0.; 1.4 |] jvp_out;
  let grad_out = Rune.grad' (fun u -> sum (Vec2.norm u)) v in
  check_arr ~msg:"norm grad at origin and (3,4)" [| 0.; 0.; 0.6; 0.8 |] grad_out

let test_hypot_separable () =
  let xs = create f64 [| 2; 1 |] [| 0.; 3. |] in
  let ys = create f64 [| 1; 3 |] [| 0.; 4.; 12. |] in
  let d = Vec2.hypot xs ys in
  equal ~msg:"hypot shape" (array int) [| 2; 3 |] (shape d);
  check_arr ~msg:"hypot values" [| 0.; 4.; 12.; 3.; 5.; 12.36931687685298 |] d;
  let gx = Rune.grad' (fun u -> sum (Vec2.hypot u ys)) xs in
  let gy = Rune.grad' (fun u -> sum (Vec2.hypot xs u)) ys in
  equal ~msg:"gx finite" bool true (Array.for_all Float.is_finite (to_array gx));
  equal ~msg:"gy finite" bool true (Array.for_all Float.is_finite (to_array gy));
  equal ~msg:"gx at x=0 is 0" (float 1e-12) 0. (item [ 0; 0 ] gx)

let test_normalize_at_origin () =
  let z = create f64 [| 2 |] [| 0.; 0. |] in
  check_arr ~msg:"normalize(0) = 0" [| 0.; 0. |] (Vec2.normalize z);
  let inv_eps = 1. /. Vec2.normalize_eps in
  let _, tx = Rune.jvp' Vec2.normalize z (create f64 [| 2 |] [| 1.; 0. |]) in
  let _, ty = Rune.jvp' Vec2.normalize z (create f64 [| 2 |] [| 0.; 1. |]) in
  check_arr ~msg:"jvp along x at 0" [| inv_eps; 0. |] tx;
  check_arr ~msg:"jvp along y at 0" [| 0.; inv_eps |] ty;
  let w = create f64 [| 2 |] [| 0.7; -1.3 |] in
  let obj v = sum Infix.(Vec2.normalize v * w) in
  let g = Rune.grad' obj z in
  let fd = central_diff_1d ~h:1e-8 obj z in
  check_arr ~eps:1e-6 ~msg:"grad vs central diff at 0" fd g

let test_normalize_unit_and_sub_eps () =
  let sub = create f64 [| 2 |] [| 1e-8; -2e-8 |] in
  let unit_v = create f64 [| 2 |] [| 3.; 4. |] in
  check_arr
    ~eps:1e-15
    ~msg:"exact unit outside normalize_eps"
    [| 0.6; 0.8 |]
    (Vec2.normalize unit_v);
  let w = create f64 [| 2 |] [| 0.4; 0.9 |] in
  let obj v = sum Infix.(Vec2.normalize v * w) in
  check_arr
    ~eps:1e-6
    ~msg:"grad vs central diff inside ball"
    (central_diff_1d ~h:1e-9 obj sub)
    (Rune.grad' obj sub);
  check_arr
    ~eps:1e-9
    ~msg:"grad vs central diff outside ball"
    (central_diff_1d ~h:1e-7 obj unit_v)
    (Rune.grad' obj unit_v)

let () =
  ignore
  @@ run
       "vec2"
       [ test "norm is zero and differentiable at the origin" test_norm_at_origin
       ; test "hypot broadcasts and differentiates across zero" test_hypot_separable
       ; test "normalize has finite linear derivative at zero" test_normalize_at_origin
       ; test
           "normalize matches central differences inside and outside its floor"
           test_normalize_unit_and_sub_eps
       ]
