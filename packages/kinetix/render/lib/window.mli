(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The interactive viewer.

    A window, a world, and a keyboard. The viewer answers the three questions a
    physics engine raises and a still cannot: does it look like the level that
    was authored, does it stay stable, and does an action do what its channel
    says.

    {b It blits the renderer's own output.} The window does not draw the world;
    it shows the image {!Kinetix.Pixel.render} produced, uploaded as one
    texture, with {!Overlay}'s marks drawn over it. So what a human sees is
    literally what a policy sees (plus the overlays), at the same cost, and
    there is no second drawing path to keep in step. The frame is rendered on
    the host at the spec's resolution — a viewer is one world, so its cost does
    not matter and its simplicity does.

    {b Controls.} The mapping is the reference editor's, because muscle memory
    and a README are both cheaper than a new convention:

    - [space] — play or pause;
    - [right]/[left] — step one physics step forward, or back through the
      history the viewer kept;
    - [r] — reset to the level's initial state;
    - arrows and digits — the action channels, via {!Controls.default};
    - [c], [v] — toggle the contact and velocity overlays;
    - [escape] or [q] — quit.

    The bindings are a value, not a hard-coded table: a level with six motor
    channels needs a different keyboard from one with a wheel. *)

module Key : sig
  (** The keys the viewer distinguishes. Anything else is ignored, because a
      viewer that steals a key from the window manager cannot be closed. *)

  type t =
    | Space
    | Left
    | Right
    | Up
    | Down
    | Digit of int (** [0] to [9] *)
    | Reset
    | Contacts
    | Velocities
    | Quit
    | Escape
end

module Controls : sig
  (** What a key press means.

      A control is a function from the key to the viewer's next command, so the
      viewer's loop has no policy in it: a script can drive a level through the
      same interface a human does, which is how a figure gets made. *)

  type command =
    | Nothing
    | Toggle_pause
    | Step of int (** physics steps; negative steps back through the history *)
    | Reset
    | Set_motor of int * float (** channel, target in [[-1;1]]; held until changed *)
    | Set_thruster of int * float (** channel, throttle in [[0;1]] *)
    | Toggle_contacts
    | Toggle_velocities
    | Quit

  type t = Key.t -> command

  (** [default] is the table above: [up]/[down] drive motor channel 0, [1] and
      [2] the thruster channels, [space] pauses, [r] resets and [escape] quits.
      A level with more channels than that is played with {!with_motor} — the
      honest limitation of a two-key axis. *)
  val default : t

  (** [with_motor digit channel t] is [t] with [digit] mapped to motor channel
      [channel], which is how a level with several motors is played. *)
  val with_motor : int -> int -> t -> t
end

(** The type for a window: a display, a world and a ring of states. *)
type t

(** [open_ ?width ?height ?title ?controls ?overlay ?history ?fps ?params spec state] is a window on [state]. It defaults to the spec's image size scaled
    by [downscale] (so a downscaled observation is displayed at its authored
    size), the default controls, overlays on, a [history] of 256 states for the
    step-back, and an [fps] of the physics rate divided by the frame skip.

    [params] is the world's parameter set, and it matters: a level records its
    own, and a viewer that stepped with {!Kinetix.Params.default} would show a
    different world from the one the file describes. It defaults to the
    defaults only so that a caller with a bare state can open a window.

    It opens a display, so it raises [Failure] when there is none: a headless
    run wants a PNG, not a window. *)
val open_
  :  ?width:int
  -> ?height:int
  -> ?title:string
  -> ?controls:Controls.t
  -> ?overlay:bool
  -> ?history:int
  -> ?fps:int
  -> ?params:('p, Nx.host) Kinetix.Params.p
  -> Kinetix.Spec.t
  -> ('s, Nx.host) Kinetix.State.s
  -> t

(** [run w] is the viewer's loop until the window closes or a control quits. *)
val run : t -> unit

(** [step w key control] advances the viewer's world one environment step with
    [control], pushes the new state onto the history and redraws. It is what a
    script uses to drive the loop frame by frame instead of {!run}: a figure
    that shows the fourth second of a rollout steps into it and screenshots. *)
val step : t -> Nx.host Nx.Rng.key -> ('s, Nx.host) Kinetix.Action.c -> unit

(** [draw w] redraws the current frame without advancing anything. *)
val draw : t -> unit

(** [state w] is the viewer's current world. *)
val state : t -> (Nx.float32_elt, Nx.host) Kinetix.State.s

(** [close w] destroys the window and releases the display. It is idempotent,
    and {!run} calls it. *)
val close : t -> unit
