(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* M5's acceptance for the picture itself: one shipped level per level set,
   rendered and encoded, byte for byte against a committed PNG.

   The fixture covers the whole pipeline a figure goes through — [Pixel.render]
   on a level file's own state, then [Png]'s transpose, flip and stored-deflate
   encode — and it is the only test in the package that would notice the five
   hundred places a drawing rule can drift: the draw order, the colour tables,
   the floor's ignored rotation, the axis order of the raster, the anti-aliasing
   ramp and the pixel's sample point.

   It is deliberately byte-exact rather than perceptual. A PNG here is a fixed
   number of bytes (stored deflate), so a mismatch is a pixel and the failure
   says which byte; a tolerance would let a colour shift through.

   Regenerate one with the tool that draws it — the still is the same code path:

   dune exec packages/kinetix/tools/kinetix_level.exe -- \
   packages/kinetix/data/levels/l/h4_cartpole.json \
   --still packages/kinetix/test/fixtures/golden/l-h4_cartpole.png

   A change to the encoder (a real deflate, say) changes every fixture and is
   regenerated the same way; a change to the renderer that moves a pixel is a
   bug or a decision, and the fixture is where the decision is recorded. *)

open Windtrap
open Kinetix

(* The package root, from whichever working directory a test runs in:
   [dune build @runtest] runs it under [_build] one level below the package and
   [dune exec] runs it at the repository root, so both shapes are tried at each
   ancestor. Everything else — the corpus and the fixtures — hangs off it. *)
let package () =
  let rec up dir n =
    let candidates =
      [ Filename.concat dir "data/levels"
      ; Filename.concat dir "packages/kinetix/data/levels"
      ]
    in
    match List.find_opt Sys.file_exists candidates with
    | Some p -> Filename.dirname (Filename.dirname p)
    | None ->
      if n = 0
      then failf "no data/levels above %s" (Sys.getcwd ())
      else up (Filename.dirname dir) (n - 1)
  in
  up (Sys.getcwd ()) 10

let data_level suite name =
  Filename.concat
    (Filename.concat (Filename.concat (package ()) "data/levels") suite)
    (name ^ ".json")

let fixture suite name =
  Filename.concat
    (Filename.concat (package ()) "test/fixtures/golden")
    (Printf.sprintf "%s-%s.png" suite name)

let read_file p =
  let ic = open_in_bin p in
  let n = in_channel_length ic in
  let s = really_input_string ic n in
  close_in ic;
  s

let first_difference a b =
  let n = Int.min (String.length a) (String.length b) in
  let rec go i = if i = n then None else if a.[i] <> b.[i] then Some i else go (i + 1) in
  go 0

(* One level per set, chosen for what it draws: a thruster on a weak body at
   [s], a motorised unicycle at [m], and the cart-pole the benchmarks use at
   [l], which has polygons, circles, joints and a goal ring at once. *)
let stills = [ "s", "h0_weak_thrust"; "m", "h0_unicycle"; "l", "h4_cartpole" ]

let check_still (suite, name) =
  let level_path = data_level suite name in
  let level = Level_io.read Nx.float32 level_path in
  let image = Pixel.render level.Level.spec level.Level.state in
  let got = Kinetix_render.Png.encode_raster image in
  let path = fixture suite name in
  let want = read_file path in
  match first_difference got want with
  | None when String.length got = String.length want -> ()
  | None ->
    failf
      "%s: the render is %d bytes and the fixture %d, so the picture's size changed"
      path
      (String.length got)
      (String.length want)
  | Some i ->
    failf
      "%s: the render differs from the fixture at byte %d (of %d). Regenerate it with \
       `dune exec packages/kinetix/tools/kinetix_level.exe -- %s --still %s` if the \
       change is intended."
      path
      i
      (String.length want)
      level_path
      path

let () =
  ignore
  @@ run
       "golden"
       [ cases
           "a still of each level set"
           ~id:(fun (suite, name) -> Printf.sprintf "%s/%s" suite name)
           stills
           check_still
       ]
