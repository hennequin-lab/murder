(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* M1's gate. The corpus is the format: every shipped file reads, the level it
   describes is internally consistent, and writing it back gives the same text.
   One difference is named and deliberate: the file records `env_params` at
   float64 (it is a dataclass of Python floats) while a level's parameters are
   float32, so those literals come back rounded. The test states that is the
   only difference by comparing the two subtrees that must be identical as
   parsed values, and the `env_params` one with a tolerance. *)

open Windtrap
open Kinetix

let root () =
  let rec up dir n =
    let candidate = Filename.concat dir "data/levels" in
    if Sys.file_exists candidate
    then candidate
    else if n = 0
    then failf "no data/levels above %s" (Sys.getcwd ())
    else up (Filename.dirname dir) (n - 1)
  in
  up (Sys.getcwd ()) 8

let read_file p =
  let ic = open_in_bin p in
  let n = in_channel_length ic in
  let s = really_input_string ic n in
  close_in ic;
  s

let files () =
  let rec walk acc dir =
    if Sys.is_directory dir
    then
      Array.fold_left
        (fun acc e -> walk acc (Filename.concat dir e))
        acc
        (Sys.readdir dir)
    else if Filename.check_suffix dir ".json"
    then dir :: acc
    else acc
  in
  Array.of_list (List.sort compare (walk [] (root ())))

(* Structural comparison of two JSON values, with a tolerance on floats: [-1]
   means "compare numbers with [rel] relative tolerance". *)
let rec same ~rel a b =
  match a, b with
  | Json.Null, Json.Null -> true
  | Json.Bool x, Json.Bool y -> Bool.equal x y
  | Json.Int x, Json.Int y -> Int.equal x y
  | Json.Float x, Json.Float y -> Float.abs (x -. y) <= rel *. Float.max 1. (Float.abs x)
  | Json.Int x, Json.Float y ->
    Float.abs (Float.of_int x -. y) <= rel *. Float.max 1. (Float.abs y)
  | Json.Float x, Json.Int y ->
    Float.abs (x -. Float.of_int y) <= rel *. Float.max 1. (Float.abs x)
  | Json.String x, Json.String y -> String.equal x y
  | Json.List x, Json.List y ->
    List.length x = List.length y && List.for_all2 (same ~rel) x y
  | Json.Object x, Json.Object y ->
    List.length x = List.length y
    && List.for_all2 (fun (k, v) (k', v') -> String.equal k k' && same ~rel v v') x y
  | _ -> false

let test_counts () =
  let levels = files () in
  let at dir =
    Array.fold_left
      (fun a f ->
         if String.equal (Filename.basename (Filename.dirname f)) dir then a + 1 else a)
      0
      levels
  in
  equal ~msg:"s" int 10 (at "s");
  equal ~msg:"m" int 24 (at "m");
  equal ~msg:"l" int 40 (at "l")

let test_reads () =
  Array.iter
    (fun path ->
       let text = read_file path in
       let level = Level_io.read Nx.float32 path in
       is_true
         ~msg:path
         (Spec.equal
            level.Level.spec
            (Spec.small
             |> fun s ->
             match Filename.basename (Filename.dirname path) with
             | "s" ->
               ignore s;
               Spec.small
             | "m" -> Spec.medium
             | _ -> Spec.large));
       is_ok
         ~msg:(path ^ " validates")
         (Result.map_error (fun m -> m) (Level.validate level));
       (* The file's own numbers: the state must not be empty. *)
       let p, c, j, t = Level.num_active level in
       ignore text;
       is_true ~msg:(Printf.sprintf "%s has a fixture" path) (p >= 4);
       is_true ~msg:(Printf.sprintf "%s counts" path) (c >= 0 && j >= 0 && t >= 0))
    (files ())

let test_round_trip () =
  Array.iter
    (fun path ->
       let original = Json.parse (read_file path) in
       let again = Json.parse (Level_io.write_string (Level_io.read Nx.float32 path)) in
       (* [env_state] and [static_env_params] must come back exactly: these are
          the bytes a format is. *)
       List.iter
         (fun key ->
            let a = Json.get key original
            and b = Json.get key again in
            is_true ~msg:(String.concat ": " [ path; key ]) (same ~rel:0. a b))
         [ "env_state"; "static_env_params" ];
       (* [env_params] differs only by float32 rounding. *)
       is_true
         ~msg:(path ^ ": env_params")
         (same ~rel:1e-6 (Json.get "env_params" original) (Json.get "env_params" again)))
    (files ())

let test_expand () =
  let small =
    Level_io.read
      Nx.float32
      (Filename.concat (Filename.concat (root ()) "s") "h0_weak_thrust.json")
  in
  let big = Level_io.expand small Spec.large in
  equal
    ~msg:"capacity"
    (array int)
    [| 12; 4; 6; 2 |]
    [| big.Level.spec.Spec.num_polygons
     ; big.Level.spec.num_circles
     ; big.Level.spec.num_joints
     ; big.Level.spec.num_thrusters
    |];
  let p0, c0, j0, t0 = Level.num_active small
  and p1, c1, j1, t1 = Level.num_active big in
  equal ~msg:"polygons kept" int p0 p1;
  equal ~msg:"circles kept" int c0 c1;
  equal ~msg:"joints kept" int j0 j1;
  equal ~msg:"thrusters kept" int t0 t1;
  is_ok ~msg:"still valid" (Result.map_error (fun m -> m) (Level.validate big))

let test_suite () =
  match Suite.of_name "s" with
  | Error m -> fail m
  | Ok suite ->
    (match Suite.load ~data_dir:(root ()) suite with
     | Error m -> fail m
     | Ok levels ->
       equal ~msg:"ten levels" int 10 (Array.length levels);
       Array.iter
         (fun (l : (Nx.float32_elt, Nx.host) Level.lvl) ->
            is_true ~msg:"the suite's capacity" (Spec.equal l.Level.spec Spec.small))
         levels)

let () =
  ignore
  @@ run
       "level_io"
       [ test "the corpus has 10, 24 and 40 levels" test_counts
       ; test "every level reads and validates" test_reads
       ; test "the round trip is the file, but for float32 params" test_round_trip
       ; test "a level expands into a larger capacity" test_expand
       ; test "a suite loads its levels" test_suite
       ]
