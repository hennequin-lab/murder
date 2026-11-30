(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* raylib splits its bindings over sublibraries: the window, the input and the
   shared types are [core], the 2D shape calls are [shapes], the texture calls
   are [textures] and the text is [text]. *)
module RC = Raylib_core
module RS = Raylib_shapes
module RT = Raylib_text
module RX = Raylib_textures

module Key = struct
  type t =
    | Space
    | Left
    | Right
    | Up
    | Down
    | Digit of int
    | Reset
    | Contacts
    | Velocities
    | Quit
    | Escape
end

module Controls = struct
  type command =
    | Nothing
    | Toggle_pause
    | Step of int
    | Reset
    | Set_motor of int * float
    | Set_thruster of int * float
    | Toggle_contacts
    | Toggle_velocities
    | Quit

  type t = Key.t -> command

  let default = function
    | Key.Space -> Toggle_pause
    | Key.Left -> Step (-1)
    | Key.Right -> Step 1
    | Key.Up -> Set_motor (0, 1.)
    | Key.Down -> Set_motor (0, -1.)
    | Key.Digit 1 -> Set_thruster (0, 1.)
    | Key.Digit 2 -> Set_thruster (1, 1.)
    | Key.Reset -> Reset
    | Key.Contacts -> Toggle_contacts
    | Key.Velocities -> Toggle_velocities
    | Key.Quit | Key.Escape -> Quit
    | Key.Digit _ -> Nothing

  (* A digit remapped to a motor channel, always forward: [default] gives the
     two arrows to channel 0 alone, so a level with several motors needs a key
     per channel. The returned digit keeps the channel it names. *)
  let with_motor digit channel table pressed =
    if pressed = Key.Digit digit then Set_motor (channel, 1.) else table pressed
end

type t =
  { spec : Kinetix.Spec.t
  ; controls : Controls.t
  ; overlay : bool
  ; initial : (Nx.float32_elt, Nx.host) Kinetix.State.s
    (** what [Reset] returns; a reset is a new episode, not a new level. *)
  ; mutable current : (Nx.float32_elt, Nx.host) Kinetix.State.s
  ; history : (Nx.float32_elt, Nx.host) Kinetix.State.s array
    (** the ring the step-back walks; one slot per physics step. *)
  ; mutable cursor : int
    (** states pushed so far, not a slot address: the slot is
        [cursor mod Array.length history]. *)
  ; mutable paused : bool
  ; channels : float array
    (** [num_actions] floats, the motors first, as the continuous encoding
        reads them. Held between steps: a key sets a level, it is not a
        momentary event. *)
  ; mutable contacts : bool
  ; mutable velocities : bool
  ; compiled : (Nx.float32_elt, Nx.host) Kinetix.Step.t
  ; physics : (Nx.float32_elt, Nx.host) Kinetix.Params.physics
  ; texture : RC.Texture.t (** one frame, uploaded whole per draw. *)
  ; pixels : RC.Color.t RC.CArray.t
    (** the CPU side of [texture], written in row order and uploaded in one
        call. *)
  ; image_width : int (** the raster's extent, [Pixel.image_size]. *)
  ; image_height : int
  ; width : int (** the window's, which is the raster stretched. *)
  ; height : int
  ; mutable closed : bool
  }

(* {1 Frame} *)

(* [Overlay] quotes colours on the 0–255 scale; raylib wants bytes. *)
let swatch (r, g, b) =
  let channel v = max 0 (min 255 (int_of_float v)) in
  RC.Color.create (channel r) (channel g) (channel b) 255

(* The clamp {!Png} uses on a 0–1 channel: scale, round, saturate. *)
let byte v =
  let x = (v *. 255.) +. 0.5 in
  if x <= 0. then 0 else if x >= 255. then 255 else int_of_float x

let rgba r g b = RC.Color.create (byte r) (byte g) (byte b) 255
let scale_x w = float_of_int w.width /. float_of_int w.image_width
let scale_y w = float_of_int w.height /. float_of_int w.image_height

(* World to window. [Pixel.world_to_pixel] lands a world point on the
   observation's pixel grid, and the window is that grid stretched over its own
   size, so the scale is the ratio of the two. A texture's rows run down while
   the raster's [y] runs up, so the vertical axis flips, as it does in {!Png}. *)
let window_point w x y =
  let px, py = Kinetix.Pixel.world_to_pixel w.spec x y in
  px *. scale_x w, float_of_int w.height -. (py *. scale_y w)

(* raylib's default font is ten pixels tall and is the only one the window
   loads. *)
let label_size = 10

let draw_mark w (mark : Overlay.mark) =
  match mark with
  | Overlay.Dot { at = x, y; radius; colour } ->
    let cx, cy = window_point w x y in
    RS.draw_circle
      (int_of_float cx)
      (int_of_float cy)
      (float_of_int radius *. scale_x w)
      (swatch colour)
  | Overlay.Segment { from = x1, y1; to_ = x2, y2; colour } ->
    let ax, ay = window_point w x1 y1 in
    let bx, by = window_point w x2 y2 in
    RS.draw_line
      (int_of_float ax)
      (int_of_float ay)
      (int_of_float bx)
      (int_of_float by)
      (swatch colour)
  | Overlay.Label { at = x, y; text; colour } ->
    let tx, ty = window_point w x y in
    RT.draw_text text (int_of_float tx) (int_of_float ty) label_size (swatch colour)

let draw w =
  let values = Nx.to_array (Kinetix.Pixel.render w.spec w.current) in
  let iw = w.image_width in
  let ih = w.image_height in
  (* The raster is [[x;y;3]] with [y] up; an image is row-major with row zero at
     the top, so row [ih - 1 - y] takes the raster's [y]. The transpose is the
     index arithmetic, not a second buffer. *)
  for x = 0 to iw - 1 do
    for y = 0 to ih - 1 do
      let from = ((x * ih) + y) * 3 in
      RC.CArray.set
        w.pixels
        (((ih - 1 - y) * iw) + x)
        (rgba values.(from) values.(from + 1) values.(from + 2))
    done
  done;
  RC.begin_drawing ();
  RC.clear_background (RC.Color.create 0 0 0 255);
  RX.update_texture w.texture (RC.to_voidp (RC.CArray.start w.pixels));
  RX.draw_texture_pro
    w.texture
    (RC.Rectangle.create 0. 0. (float_of_int iw) (float_of_int ih))
    (RC.Rectangle.create 0. 0. (float_of_int w.width) (float_of_int w.height))
    (RC.Vector2.create 0. 0.)
    0.
    RC.Color.white;
  if w.overlay
  then
    List.iter
      (draw_mark w)
      (Overlay.all ~velocities:w.velocities ~contacts:w.contacts w.spec w.current);
  RC.end_drawing ()

(* {1 The world} *)

let push w state =
  w.history.(w.cursor mod Array.length w.history) <- state;
  w.cursor <- w.cursor + 1

(* One slot back is one physics step back: [push] stores the state the world
   came from, so the slot under the new cursor is that state. *)
let back w =
  if w.cursor > 0
  then (
    w.cursor <- w.cursor - 1;
    w.current <- w.history.(w.cursor mod Array.length w.history))

(* The continuous encoding: a keyboard axis is a number in a range, and
   [Action.process] clamps a motor to [-1;1] and a thruster to [0;1], so a
   channel cannot leave its box however a control table sets it. *)
let control_of_channels w =
  let action = Nx.create Nx.float32 [| Array.length w.channels |] w.channels in
  Kinetix.Action.process `Continuous w.spec w.current action

let physics_step w control =
  push w w.current;
  w.current <- Kinetix.Step.run w.compiled w.physics w.current control

(* One environment step is [frame_skip] physics steps under one action, which
   is what {!Kinetix.Env} does and why the frame rate is the physics rate over
   the skip. *)
let environment_step w =
  let control = control_of_channels w in
  for _ = 1 to w.spec.Kinetix.Spec.frame_skip do
    physics_step w control
  done

(* [Step n] moves [n] physics steps forward under the current channels, or back
   through the ring, which is a history read and not a simulation. *)
let step_by w n =
  if n >= 0
  then (
    let control = control_of_channels w in
    for _ = 1 to n do
      physics_step w control
    done)
  else
    for _ = 1 to -n do
      back w
    done

let reset w =
  w.current <- w.initial;
  w.cursor <- 0

(* [Controls.t] is a caller's value, so a channel it names may be one this
   capacity does not have; the event loop ignores that instead of raising. *)
let set_channel w index value =
  if index >= 0 && index < Array.length w.channels then w.channels.(index) <- value

let apply w quit (command : Controls.command) =
  match command with
  | Nothing -> ()
  | Toggle_pause -> w.paused <- not w.paused
  | Step n -> step_by w n
  | Reset -> reset w
  | Set_motor (channel, target) -> set_channel w channel target
  | Set_thruster (channel, target) ->
    set_channel w (w.spec.Kinetix.Spec.num_motor_bindings + channel) target
  | Toggle_contacts -> w.contacts <- not w.contacts
  | Toggle_velocities -> w.velocities <- not w.velocities
  | Quit -> quit := true

(* {1 Input} *)

(* The keys the viewer distinguishes. Anything else stays the window manager's,
   which is what keeps the window closable. *)
let bindings =
  [ RC.Key.Space, Key.Space
  ; RC.Key.Left, Key.Left
  ; RC.Key.Right, Key.Right
  ; RC.Key.Up, Key.Up
  ; RC.Key.Down, Key.Down
  ; RC.Key.Zero, Key.Digit 0
  ; RC.Key.One, Key.Digit 1
  ; RC.Key.Two, Key.Digit 2
  ; RC.Key.Three, Key.Digit 3
  ; RC.Key.Four, Key.Digit 4
  ; RC.Key.Five, Key.Digit 5
  ; RC.Key.Six, Key.Digit 6
  ; RC.Key.Seven, Key.Digit 7
  ; RC.Key.Eight, Key.Digit 8
  ; RC.Key.Nine, Key.Digit 9
  ; RC.Key.R, Key.Reset
  ; RC.Key.C, Key.Contacts
  ; RC.Key.V, Key.Velocities
  ; RC.Key.Q, Key.Quit
  ; RC.Key.Escape, Key.Escape
  ]

let poll w quit (code, key) =
  match w.controls key with
  (* A channel is a level that a key holds, so it is read while the key is
     down; every other command happens once per press. *)
  | (Controls.Set_motor _ | Controls.Set_thruster _) as command ->
    if RC.is_key_down code then apply w quit command
  | command -> if RC.is_key_pressed code then apply w quit command

(* {1 The interface} *)

let close w =
  if not w.closed
  then (
    w.closed <- true;
    RX.unload_texture w.texture;
    RC.close_window ())

let open_ ?width ?height ?title ?controls ?overlay ?history ?fps ?params spec state =
  (* A viewer is one world and its window is [float32], like every level file;
     a caller may hold the state and the parameters in another dtype, so this
     is where the two meet. *)
  let state = Kinetix.State.cast Nx.float32 state in
  let params =
    match params with
    | None -> Kinetix.Params.default Nx.float32
    | Some p -> Kinetix.Params.cast Nx.float32 p
  in
  let image_width, image_height = Kinetix.Pixel.image_size spec in
  (* The window defaults to the authored screen, so a pixel of the observation
     is one of the display and a downscaled level is shown at the size it was
     drawn at. *)
  let width = Option.value width ~default:(image_width * spec.Kinetix.Spec.downscale) in
  let height =
    Option.value height ~default:(image_height * spec.Kinetix.Spec.downscale)
  in
  RC.init_window width height (Option.value title ~default:"kinetix");
  (* The bindings' init is void, so a display that did not open is only visible
     in the window's own state. *)
  if not (RC.is_window_ready ())
  then failwith "kinetix: Window.open_: raylib could not open a window";
  RC.set_target_fps (Option.value fps ~default:(60 / max 1 spec.Kinetix.Spec.frame_skip));
  let image = RX.gen_image_color image_width image_height (RC.Color.create 0 0 0 255) in
  let texture = RX.load_texture_from_image image in
  RX.unload_image image;
  (* A ring of no slots cannot be indexed; a viewer asked for no history keeps
     the one state it came from, which is the smallest ring that still steps
     back. *)
  let capacity = max 1 (Option.value history ~default:256) in
  { spec
  ; controls = Option.value controls ~default:Controls.default
  ; overlay = Option.value overlay ~default:true
  ; initial = state
  ; current = state
  ; history = Array.make capacity state
  ; cursor = 0
  ; paused = false
  ; channels = Array.make (Kinetix.Spec.num_actions spec) 0.
  ; contacts = true
  ; velocities = true
  ; compiled =
      Kinetix.Step.compile
        (Kinetix.Step.config spec)
        (Kinetix.Pairing.create spec)
        params.Kinetix.Params.physics
  ; physics = params.Kinetix.Params.physics
  ; texture
  ; pixels =
      RC.CArray.make
        RC.Color.t
        ~initial:(RC.Color.create 0 0 0 255)
        (image_width * image_height)
  ; image_width
  ; image_height
  ; width
  ; height
  ; closed = false
  }

let run w =
  let quit = ref false in
  while (not !quit) && not (RC.window_should_close ()) do
    List.iter (poll w quit) bindings;
    if not w.paused then environment_step w;
    draw w
  done;
  close w

let step w (_ : Nx.host Nx.Rng.key) control =
  (* The window's world is [float32] and a script may hold its control in
     another dtype, so the cast is where the two meet. *)
  let control = Kinetix.Action.cast Nx.float32 control in
  for _ = 1 to w.spec.Kinetix.Spec.frame_skip do
    physics_step w control
  done;
  draw w

let state w = w.current
