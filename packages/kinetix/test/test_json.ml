(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The level corpus is the only specification of the file format with any
   weight, so the reader is tested on it rather than on a fixture written here:
   every file parses, and printing the parsed value gives the file back, byte
   for byte. That is what makes a level file a *format* and not a dump this
   package happens to produce. *)

open Windtrap
open Kinetix

(* Dune runs a test in its own build directory, where the corpus is a copy of
   [data/] at the package root. Walk up rather than trusting the working
   directory, and say which directory failed if there is none. *)
let data_dir () =
  let rec up dir n =
    let candidate = Filename.concat dir "data/levels" in
    if Sys.file_exists candidate
    then candidate
    else if n = 0
    then failf "no data/levels above %s" (Sys.getcwd ())
    else up (Filename.dirname dir) (n - 1)
  in
  up (Sys.getcwd ()) 8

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
  Array.of_list (List.sort compare (walk [] (data_dir ())))

let read_file p =
  let ic = open_in_bin p in
  let n = in_channel_length ic in
  let s = really_input_string ic n in
  close_in ic;
  s

let test_repr () =
  let cases =
    [ 0., "0.0"
    ; 2.5, "2.5"
    ; 1., "1.0"
    ; -1., "-1.0"
    ; 0.1, "0.1"
    ; 1e16, "1e+16"
    ; 1e15, "1000000000000000.0"
    ; 1e-05, "1e-05"
    ; 1.1920928955078125e-07, "1.1920928955078125e-07"
    ; 123456789.123456789, "123456789.12345679"
    ]
  in
  List.iter
    (fun (x, s) -> equal ~msg:(Printf.sprintf "repr %g" x) string s (Json.float_repr x))
    cases

let test_parse_small () =
  let v =
    Json.parse {|{"a": 1, "b": [1.5, -2e3], "c": {"0": true, "1": null}, "d": "x\"y"}|}
  in
  equal int 1 (Json.int (Json.get "a" v));
  equal int 2 (List.length (Json.list (Json.get "b" v)));
  equal int 2 (List.length (Json.object_ (Json.get "c" v)));
  match Json.get "d" v with
  | Json.String s -> equal string "x\"y" s
  | _ -> fail "d is not a string"

let test_garbage () =
  raises_match ~msg:"trailing text" (Exn.invalid_arg ~sub:"end of the text") (fun () ->
    ignore (Json.parse {|{"a": 1} x|}));
  raises_match ~msg:"truncated" (Exn.invalid_arg ~sub:"expected a value") (fun () ->
    ignore (Json.parse {|{"a": |}));
  raises_match ~msg:"the empty string" (Exn.invalid_arg ~sub:"byte 0") (fun () ->
    ignore (Json.parse ""))

let test_corpus_round_trip () =
  let files = files () in
  equal ~msg:"74 files" int 74 (Array.length files);
  Array.iter
    (fun f ->
       let text = read_file f in
       let again = Json.to_string (Json.parse text) in
       equal ~msg:f string text again)
    files

let () =
  ignore
  @@ run
       "json"
       [ test "CPython's float repr" test_repr
       ; test "a small document parses" test_parse_small
       ; test "malformed text raises" test_garbage
       ; test "every level file round trips byte for byte" test_corpus_round_trip
       ]
