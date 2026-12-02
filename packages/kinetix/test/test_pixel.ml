(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Kinetix

let test_image_size () =
  let w, h = Pixel.image_size Spec.large in
  equal int 125 w;
  equal int 125 h;
  let w, h = Pixel.image_size { Spec.large with downscale = 1 } in
  equal int 500 w;
  equal int 500 h

let test_scale_is_integer () =
  (* 100 / 4 is 25, and 50 / 4 is 12, not 12.5: the reference divides in
     integers and a half-pixel offset would move every shape. *)
  equal int 25 (Pixel.pixels_per_unit Spec.large);
  equal int 12 (Pixel.pixels_per_unit { Spec.large with pixels_per_unit = 50 })

let test_round_trip () =
  List.iter
    (fun spec ->
       let ppu = Float.of_int (Pixel.pixels_per_unit spec) in
       List.iter
         (fun (x, y) ->
            let i, j = Pixel.world_to_pixel spec x y in
            is_true ~msg:"px" (Float.abs (i -. (x *. ppu)) < 1e-9);
            is_true ~msg:"py" (Float.abs (j -. (y *. ppu)) < 1e-9);
            let x', y' = Pixel.pixel_to_world spec i j in
            is_true ~msg:"round trip x" (Float.abs (x' -. x) < 1e-9);
            is_true ~msg:"round trip y" (Float.abs (y' -. y) < 1e-9))
         [ 0., 0.; 1., 1.; 2.5, 2.5; 5., 5. ])
    [ Spec.small; Spec.large ]

let test_cost_model () =
  (* The grid times three plus one coverage per shape. *)
  let w, h = Pixel.image_size Spec.large in
  equal int (w * h * (3 + Spec.num_shapes Spec.large)) (Pixel.cost Spec.large)

let () =
  ignore
  @@ run
       "pixel"
       [ test "the image is the screen over the downscale" test_image_size
       ; test "pixels per unit divides in integers" test_scale_is_integer
       ; test "world and pixel round trip" test_round_trip
       ; test "the cost model counts pixels and shapes" test_cost_model
       ]
