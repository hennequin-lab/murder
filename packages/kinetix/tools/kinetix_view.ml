(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The viewer, which is the whole of what a window needs: read a level, open a
   window on its state, run the loop. Everything the loop does — blitting
   {!Pixel.render}'s output, the overlays, the key table, the history ring for
   the step-back — is {!Kinetix_render.Window}, because a viewer is one world
   and its cost does not matter, so it must not grow a second way of drawing.

   It is a separate executable from `kinetix_level` on purpose: that one is
   headless and a figure or a metric can run on a machine with no display,
   while this one raises [Failure] when there is none. *)

open Kinetix

let usage =
  "usage: kinetix_view LEVEL.json [--width W] [--height H] [--no-overlay] [--history N] \
   [--fps N]\n\
  \  --width W      window width in pixels (default: the spec's image size)\n\
  \  --height H     window height in pixels (default: the spec's image size)\n\
  \  --no-overlay   start with the debug overlays off\n\
  \  --history N    states kept for the step-back (default: 256)\n\
  \  --fps N        display rate (default: the physics rate over the frame skip)\n\n\
   keys: space play/pause, arrows and digits drive the action channels, c and v toggle \
   the contact and velocity overlays, r resets, escape or q quits.\n"

let die fmt =
  Printf.ksprintf
    (fun m ->
       prerr_endline m;
       exit 1)
    fmt

let () =
  let args = Array.to_list Sys.argv |> List.tl in
  let path = ref None
  and width = ref None
  and height = ref None
  and overlay = ref true
  and history = ref None
  and fps = ref None in
  let rec parse = function
    | [] -> ()
    | "--width" :: v :: rest ->
      width := Some (int_of_string v);
      parse rest
    | "--height" :: v :: rest ->
      height := Some (int_of_string v);
      parse rest
    | "--no-overlay" :: rest ->
      overlay := false;
      parse rest
    | "--history" :: v :: rest ->
      history := Some (int_of_string v);
      parse rest
    | "--fps" :: v :: rest ->
      fps := Some (int_of_string v);
      parse rest
    | ("--help" | "-h") :: _ ->
      print_string usage;
      exit 0
    | flag :: _ when String.length flag > 1 && flag.[0] = '-' ->
      die "unknown flag %s\n%s" flag usage
    | file :: rest ->
      path := Some file;
      parse rest
  in
  parse args;
  match !path with
  | None ->
    print_string usage;
    exit 1
  | Some path ->
    let level = Level_io.read Nx.float32 path in
    let p, c, j, t = Level.num_active level in
    Printf.printf
      "%s: %s\n  active: %d polygons, %d circles, %d joints, %d thrusters\n%!"
      (Filename.basename path)
      (Format.asprintf "%a" Spec.pp level.Level.spec)
      p
      c
      j
      t;
    (* The optional arguments are passed only when given, so the window's own
       defaults stay the defaults rather than being restated here. *)
    let w =
      Kinetix_render.Window.open_
        ?width:!width
        ?height:!height
        ?title:(Some (Filename.basename path))
        ?history:!history
        ?fps:!fps
        ~overlay:!overlay
        ~params:level.Level.params
        level.Level.spec
        level.Level.state
    in
    Kinetix_render.Window.run w
