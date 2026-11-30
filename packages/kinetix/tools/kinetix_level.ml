(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The tool the milestones ask for, in one executable: read a level, say what
   is in it, step it and write a PNG per frame, print the manifolds of a settled
   pose, or play it under a random policy. No CLI library: the arguments are
   four flags and a path, and a dependency for that would be a dependency for
   nothing. *)

open Kinetix

let usage =
  "usage: kinetix_level LEVEL.json [--still PATH] [--step N] [--frames DIR] [--contacts] \
   [--play N] [--policy random]\n\
  \  (no flag)    print the capacity, the active counts and the roles\n\
  \  --still P    write the current state as one PNG, P\n\
  \  --step N     step the level N times, writing one PNG per step to --frames\n\
  \  --contacts   print the active manifolds of the state\n\
  \  --play N     step the level N times under a random policy and print the return\n"

let die fmt =
  Printf.ksprintf
    (fun m ->
       prerr_endline m;
       exit 1)
    fmt

let read_level path = Level_io.read Nx.float32 path

let () =
  let args = Array.to_list Sys.argv |> List.tl in
  let path = ref None
  and still = ref None
  and steps = ref None
  and frames = ref "out"
  and contacts = ref false
  and play = ref None
  and downscale = ref None
  and inspect = ref false in
  let rec parse = function
    | [] -> ()
    | "--still" :: p :: rest ->
      still := Some p;
      parse rest
    | "--step" :: n :: rest ->
      steps := Some (int_of_string n);
      parse rest
    | "--frames" :: d :: rest ->
      frames := d;
      parse rest
    | "--contacts" :: rest ->
      contacts := true;
      parse rest
    | "--inspect" :: rest ->
      inspect := true;
      parse rest
    | "--play" :: n :: rest ->
      play := Some (int_of_string n);
      parse rest
    | "--downscale" :: n :: rest ->
      downscale := Some (int_of_string n);
      parse rest
    | "--policy" :: _ :: rest -> parse rest
    | "--help" :: _ | "-h" :: _ ->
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
    let level = read_level path in
    let spec =
      match !downscale with
      | None -> level.Level.spec
      | Some d -> { level.Level.spec with Spec.downscale = d }
    in
    let level = { level with Level.spec } in
    let params = level.Level.params in
    let physics = params.Params.physics in
    let pairing = Pairing.create spec in
    let config = Step.config spec in
    let control = Action.create Nx.float32 spec in
    let p, c, j, t = Level.num_active level in
    Printf.printf
      "%s: %s\n  active: %d polygons, %d circles, %d joints, %d thrusters\n"
      (Filename.basename path)
      (Format.asprintf "%a" Spec.pp spec)
      p
      c
      j
      t;
    if !inspect
    then (
      let st = level.Level.state in
      let show kind array role pos inv nv radius =
        Array.iteri
          (fun i active ->
             if active <> 0.
             then
               Printf.printf
                 "  %s %2d role=%ld pos=(%.2f,%.2f) inv=%.3f nv=%ld r=%.3f\n"
                 kind
                 i
                 role.(i)
                 pos.(i * 2)
                 pos.((i * 2) + 1)
                 inv.(i)
                 nv.(i)
                 radius.(i))
          array
      in
      show
        "poly"
        (Nx.to_array st.State.polygon.active)
        (Nx.to_array st.role.polygon)
        (Nx.to_array st.polygon.position)
        (Nx.to_array st.polygon.inverse_mass)
        (Nx.to_array st.polygon.n_vertices)
        (Nx.to_array st.polygon.radius);
      show
        "circ"
        (Nx.to_array st.circle.active)
        (Nx.to_array st.role.circle)
        (Nx.to_array st.circle.position)
        (Nx.to_array st.circle.inverse_mass)
        (Nx.to_array st.circle.n_vertices)
        (Nx.to_array st.circle.radius));
    (match Level.validate level with
     | Ok () -> ()
     | Error m -> Printf.printf "  invalid: %s\n" m);
    if !contacts
    then (
      let state = Collision.manifolds pairing level.Level.state in
      Printf.printf "  active manifolds: %d\n" (Contact.num_active state.State.contact));
    (* The still is the whole pipeline in one call: [Pixel.render], then
       [Png]'s transpose and encode. It is what the golden fixtures under
       [test/fixtures/golden] are made with. *)
    (match !still with
     | None -> ()
     | Some p ->
       Kinetix_render.Png.save_raster p (Pixel.render spec level.Level.state);
       Printf.printf "  wrote %s\n" p);
    (match !steps with
     | None -> ()
     | Some n ->
       let state = ref level.Level.state in
       for i = 1 to n do
         state := Step.step config pairing physics !state control;
         let image = Pixel.render spec !state in
         let path = Filename.concat !frames (Printf.sprintf "frame%03d.png" i) in
         Kinetix_render.Png.save_raster path image
       done;
       Printf.printf "  wrote %d frames to %s\n" n !frames);
    (match !play with
     | None -> ()
     | Some n ->
       let state = ref level.Level.state in
       let key = ref (Nx.Rng.key 0) in
       let total = ref 0.
       and solved = ref 0 in
       for _ = 1 to n do
         let keys = Nx.Rng.split ~n:2 !key in
         key := keys.(0);
         let action = Action.sample `Continuous spec Nx.float32 keys.(1) in
         let control = Action.process `Continuous spec !state action in
         state := Step.step config pairing physics !state control;
         total := !total +. Nx.item [] (Reward.sparse spec !state);
         if Nx.item [] (Reward.info spec !state).Reward.solved <> 0. then incr solved
       done;
       Printf.printf
         "  %d steps under a random policy: return %g, solved in %d of them\n"
         n
         !total
         !solved)
