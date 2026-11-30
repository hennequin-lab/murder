(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* An observation is a contract between a world and a model, so the contract is
   the shapes: every kind, at every preset, must produce what
   [Observation.shape] says, and [get] must produce a value of that shape with
   finite entries. The feature values themselves are the note's; what a wrong
   port breaks is the layout. *)

open Windtrap
open Kinetix

let level spec = Level.create Nx.float32 spec

let test_flat_shape () =
  List.iter
    (fun spec ->
       let p = spec.Spec.num_polygons
       and c = spec.num_circles
       and j = spec.num_joints
       and t = spec.num_thrusters
       and sf = spec.num_static_fixated
       and n = Spec.num_shapes spec in
       let expected =
         ((p - (sf - 1)) * 26) + (c * 18) + (j * (22 + (2 * n))) + (t * (8 + n)) + 1
       in
       match Observation.shape `Symbolic_flat spec with
       | Observation.Tensor shape ->
         equal ~msg:"flat width" (array int) [| expected |] shape
       | _ -> fail "symbolic_flat is a tensor")
    [ Spec.small; Spec.medium; Spec.large; Spec.default ]

let test_blind_shape () =
  match Observation.shape `Blind Spec.small with
  | Observation.Tensor shape ->
    equal (array int) [| Spec.small.Spec.max_timesteps + 1 |] shape
  | _ -> fail "blind is a tensor"

let test_pixels_shape () =
  match Observation.shape `Pixels Spec.large with
  | Observation.Pixels (image, info) ->
    let w, h = Pixel.image_size Spec.large in
    equal ~msg:"image" (array int) [| w; h; 3 |] image;
    equal ~msg:"gravity" (array int) [| 1 |] info
  | _ -> fail "pixels is a tree"

let test_entity_shape () =
  match Observation.shape `Symbolic_entity Spec.small with
  | Observation.Entity fields ->
    equal ~msg:"eleven fields" int 11 (List.length fields);
    let find name =
      match List.assoc_opt name fields with
      | Some shape -> shape
      | None -> failf "no field %s" name
    in
    equal ~msg:"polygons" (array int) [| 5; 26 |] (find "polygons");
    equal ~msg:"circles" (array int) [| 2; 18 |] (find "circles");
    equal ~msg:"joints" (array int) [| 2; 22 |] (find "joints");
    equal ~msg:"thrusters" (array int) [| 1; 8 |] (find "thrusters");
    equal ~msg:"attention" (array int) [| 4; 7; 7 |] (find "attention")
  | _ -> fail "symbolic_entity is an entity"

let test_get_shapes () =
  List.iter
    (fun spec ->
       let l = level spec in
       List.iter
         (fun kind ->
            let value = Observation.get kind spec l.Level.state in
            let shape = Observation.shape kind spec in
            let check name actual expected =
              equal ~msg:(name ^ " shape") (array int) expected (Nx.shape actual)
            in
            match value, shape with
            | Observation.Tensor x, Observation.Tensor s -> check "tensor" x s
            | Observation.Pixels { image; global_info }, Observation.Pixels (i, g) ->
              check "image" image i;
              check "gravity" global_info g
            | Observation.Entity e, Observation.Entity fields ->
              List.iter
                (fun (name, s) ->
                   let value =
                     match name with
                     | "polygons" -> e.Observation.Entity.polygons
                     | "circles" -> e.circles
                     | "joints" -> e.joints
                     | "thrusters" -> e.thrusters
                     | "polygon_mask" -> e.polygon_mask
                     | "circle_mask" -> e.circle_mask
                     | "joint_mask" -> e.joint_mask
                     | "thruster_mask" -> e.thruster_mask
                     | "joint_indices" -> Nx.cast Nx.float32 e.joint_indices
                     | "thruster_indices" -> Nx.cast Nx.float32 e.thruster_indices
                     | "attention" -> e.attention
                     | other -> failf "unknown field %s" other
                   in
                   check name value s)
                fields
            | _ -> fail "kind and shape disagree")
         [ `Symbolic_flat; `Symbolic_flat_padded; `Blind ])
    [ Spec.small; Spec.large ]

let test_features_are_finite () =
  let spec = Spec.large in
  let l, _, _ =
    Level.add_circle (level spec) ~position:(2.5, 2.5) ~radius:0.3 ~role:1 ()
  in
  List.iter
    (fun kind ->
       match Observation.get kind spec l.Level.state with
       | Observation.Tensor x ->
         is_true ~msg:"finite" (Nx.item [] (Nx.all (Nx.isfinite x)))
       | _ -> ())
    [ `Symbolic_flat; `Symbolic_flat_padded; `Blind ]

let test_pixels_follow_the_state () =
  (* The pixel observation is the renderer: an empty world and a world with a
     green ball in it must differ. *)
  let spec = Spec.large in
  let a = Observation.get `Pixels spec (level spec).Level.state in
  let l, _, _ = Level.add_circle (level spec) ~position:(1., 1.) ~radius:0.5 ~role:1 () in
  let b = Observation.get `Pixels spec l.Level.state in
  match a, b with
  | Observation.Pixels { image = x; _ }, Observation.Pixels { image = y; _ } ->
    is_true
      ~msg:"the ball changes the image"
      (Array.exists2
         (fun p q -> Float.abs (p -. q) > 1e-3)
         (Nx.to_array x)
         (Nx.to_array y))
  | _ -> fail "pixels is a tree"

let () =
  ignore
  @@ run
       "observation"
       [ test "the flat vector's width" test_flat_shape
       ; test "blind is the timestep one-hot" test_blind_shape
       ; test "pixels is image plus gravity" test_pixels_shape
       ; test "the entity record's shapes" test_entity_shape
       ; test "get returns what shape says" test_get_shapes
       ; test "every feature is finite" test_features_are_finite
       ; test "the pixel observation is the renderer" test_pixels_follow_the_state
       ]
