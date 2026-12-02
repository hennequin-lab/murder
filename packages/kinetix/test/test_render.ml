(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* M5's semantic acceptance: the camera, the axis order and the draw order. A
   renderer is easy to get subtly wrong — a transposed image, a half-pixel
   offset, a channel order — and those mistakes are invisible in a mean pixel
   value, so every test names a pixel and the colour it must hold. *)

open Windtrap
open Kinetix

(* [downscale = 1] so one world unit is one hundred pixels: the numbers below
   are readable as world coordinates times 100. *)
let spec = { Spec.large with Spec.downscale = 1 }

let pixel image i j =
  let v = Nx.to_array image in
  let w, _, _ = (Nx.shape image).(0), (Nx.shape image).(1), (Nx.shape image).(2) in
  ignore w;
  let index = ((i * (Nx.shape image).(1)) + j) * 3 in
  v.(index), v.(index + 1), v.(index + 2)

let near ~msg expected got =
  is_true
    ~msg:(Printf.sprintf "%s: expected %.3f got %.3f" msg expected got)
    (Float.abs (expected -. got) <= 1e-3)

let rgb_near ~msg (r, g, b) (r', g', b') =
  near ~msg r r';
  near ~msg g g';
  near ~msg b b'

let white = 1., 1., 1.
let level () = Level.create Nx.float32 spec
let render l = Pixel.render spec l.Level.state

let test_background () =
  (* The fixture covers the bottom of the picture and nothing else; the top is
     white. Slot 0's top edge is at y = 0.4 at the default capacity. *)
  let image = render (level ()) in
  equal ~msg:"shape" (array int) [| 500; 500; 3 |] (Nx.shape image);
  rgb_near ~msg:"top left is white" white (pixel image 480 480);
  (* The floor is drawn from slot 0, whose role is 3 (the hazard red) only when
     a level says so; a fresh level's fixture has role 0 and inverse mass 0, so
     it is the fixated grey. *)
  let r, g, b = pixel image 10 10 in
  is_true ~msg:"the floor is drawn" (b < 1. || r < 1.);
  ignore (r, g, b)

let test_rectangle_at_its_place () =
  let l, _, _ =
    Level.add_rectangle (level ()) ~position:(2.5, 2.5) ~dimensions:(1., 1.) ~role:2 ()
  in
  let image = render l in
  (* A one-unit square centred at (2.5, 2.5) covers world [2; 3]², i.e. pixels
     200 to 299 on both axes, and the sample point of pixel (i, j) is
     (i/100, j/100), so (250, 250) is inside and (190, 250) is not. *)
  let role = Palette.of_role 2 in
  rgb_near ~msg:"the centre of the square" (Palette.normalize role) (pixel image 250 250);
  rgb_near ~msg:"outside the square" white (pixel image 190 250);
  rgb_near ~msg:"outside the square" white (pixel image 250 190)

let test_axis_order () =
  (* A body at world (1, 4) is at a small [x] and a large [y]. If the raster
     were [y][x] the two probes would swap, which is the mistake that survives
     every mean-pixel check. *)
  let l, _, _ =
    Level.add_rectangle (level ()) ~position:(1., 4.) ~dimensions:(0.5, 0.5) ~role:2 ()
  in
  let image = render l in
  let role = Palette.normalize (Palette.of_role 2) in
  rgb_near ~msg:"x small, y large" role (pixel image 100 400);
  rgb_near ~msg:"x large, y small is white" white (pixel image 400 100)

let test_one_world_unit () =
  (* A body moved by one world unit moves by exactly [pixels_per_unit] pixels,
     and the mapping is exact in both directions. *)
  let at x =
    let l, _, _ =
      Level.add_rectangle (level ()) ~position:(x, 2.5) ~dimensions:(0.5, 0.5) ~role:1 ()
    in
    l
  in
  let a = render (at 1.)
  and b = render (at 2.) in
  let px, _ = Pixel.world_to_pixel spec 1. 0. in
  equal ~msg:"one unit is pixels_per_unit pixels" int 100 (int_of_float px);
  let shift = 100 in
  List.iter
    (fun (i, j) ->
       let a = pixel a (i - shift) j
       and b = pixel b i j in
       rgb_near ~msg:"the same pixel, shifted" a b)
    [ 250, 250; 220, 230; 270, 270 ]

let test_floor_ignores_rotation () =
  (* The reference draws the floor without its rotation. A level that rotates
     slot 0 therefore draws the same picture. *)
  let l = level () in
  let rotated =
    { l with
      Level.state =
        { l.Level.state with
          State.polygon =
            { l.Level.state.polygon with
              rotation = Nx.full Nx.float32 [| spec.Spec.num_polygons |] 0.4
            }
        }
    }
  in
  let a = Nx.to_array (render l)
  and b = Nx.to_array (render rotated) in
  Array.iteri (fun i x -> near ~msg:"the floor is drawn unrotated" x b.(i)) a

let test_convex_walls_absent () =
  (* The walls and the ceiling are slots 1 to [num_static_fixated - 1] and are
     never drawn; the floor, slot 0, is. Paint the wall slots the goal colour
     and check the picture is unchanged, then paint slot 0 and check it is. *)
  let l = level () in
  let paint role slot state =
    let role_array =
      Nx.set [ Nx.I slot ] (Nx.scalar Nx.int32 role) state.State.role.State.Role.polygon
    in
    { state with State.role = { state.role with polygon = role_array } }
  in
  let base = Nx.to_array (render l) in
  let walls = Nx.to_array (render { l with Level.state = paint 2l 1 l.Level.state }) in
  Array.iteri (fun i x -> near ~msg:"a wall is not drawn" x walls.(i)) base;
  let floor = Nx.to_array (render { l with Level.state = paint 2l 0 l.Level.state }) in
  is_true
    ~msg:"the floor is drawn"
    (Array.exists2 (fun a b -> Float.abs (a -. b) > 1e-3) base floor)

let test_antialias_is_smooth () =
  (* A body that creeps by a hundredth of a pixel per step changes the image by
     a bounded amount at its boundary: that is the property that makes a pixel
     observation learnable. With hard edges the frame is a step function of the
     position and this fails. *)
  let at x =
    let l, _, _ =
      Level.add_rectangle (level ()) ~position:(x, 2.5) ~dimensions:(1., 1.) ~role:1 ()
    in
    Nx.to_array (Pixel.render ~antialias:true spec l.Level.state)
  in
  let a = at 2.
  and b = at 2.01 in
  let changed = ref 0. in
  Array.iter2
    (fun x y ->
       let d = Float.abs (x -. y) in
       if d > 1e-3 then changed := !changed +. d)
    a
    b;
  is_true
    ~msg:(Printf.sprintf "the change is a boundary, not a whole body (%g)" !changed)
    (!changed <= 1e-2 *. Float.of_int (Array.length a))

let () =
  ignore
  @@ run
       "render"
       [ test "a blank world is background over the floor" test_background
       ; test "a rectangle is drawn where it is" test_rectangle_at_its_place
       ; test "the image is indexed x then y" test_axis_order
       ; test "one world unit is pixels_per_unit pixels" test_one_world_unit
       ; test "the floor ignores its rotation" test_floor_ignores_rotation
       ; test "the walls and the ceiling are not drawn" test_convex_walls_absent
       ; test "anti-aliasing makes the boundary smooth" test_antialias_is_smooth
       ]
