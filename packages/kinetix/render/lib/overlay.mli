(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Debug marks drawn on top of a frame.

    The pixel observation is what a model sees and must not carry anything a
    policy would not see. A human looking at the same world wants more: where
    the contacts are, which way the bodies are moving, how far the goal is.
    This module is that difference — a host-side description of marks, which
    {!Window} draws over the image it blits.

    It is host data on purpose. An overlay is a diagnostic, drawn once per
    displayed frame on one machine, not a tensor in a training batch; making it
    part of the renderer would put its cost in every step of every world.

    Positions are world coordinates. The window converts them with
    {!Kinetix.Pixel.world_to_pixel}, so an overlay lands where the shape it
    describes is drawn, at any downscale. *)

(** On the 0–255 scale, as {!Kinetix.Palette} quotes them. *)
type colour = float * float * float

type mark =
  | Dot of
      { at : float * float (** world *)
      ; radius : int (** pixels *)
      ; colour : colour
      }
  | Segment of
      { from : float * float
      ; to_ : float * float
      ; colour : colour
      }
  | Label of
      { at : float * float
      ; text : string
      ; colour : colour
      }

type t = mark list

val empty : t

(** [contacts spec t] is a dot at every active manifold's contact point,
    coloured by depth: green where the surfaces just touch, amber at half the
    configured slop, red at a hundredth of a world unit of penetration.
    Overlapping pairs therefore read as a colour, which is the fastest way to
    see that a solver is fighting itself.

    It reads the manifolds the last step left in the state, so a paused frame
    shows the contacts that were solved, not the ones a fresh check would find. *)
val contacts : Kinetix.Spec.t -> ('s, Nx.host) Kinetix.State.s -> t

(** [velocities spec t] is one segment per body with mass, from its centroid
    along its velocity, in blue, and its angular velocity as a short arc chord
    in cyan. [scale] multiplies the velocity, which one world unit per second
    rarely needs; it defaults to a tenth of a second of motion, so the drawn
    length is the distance the body would cover in that time. *)
val velocities : ?scale:float -> Kinetix.Spec.t -> ('s, Nx.host) Kinetix.State.s -> t

(** [resolution spec] is the world box's outline, so a frame shows where the
    screen ends even when gravity is off and nothing is drawn there. *)
val resolution : Kinetix.Spec.t -> t

(** [status spec t] is one label: the timestep, the goal distance and whether
    the last step solved it. It is a label and not a number in the image
    because a policy must not read it. *)
val status : Kinetix.Spec.t -> ('s, Nx.host) Kinetix.State.s -> t

(** [all spec t] is the four above, which is what the window shows by default.
    The two flags let a caller drop the busiest layers; the status line and the
    world box are always there. *)
val all
  :  ?velocities:bool
  -> ?contacts:bool
  -> Kinetix.Spec.t
  -> ('s, Nx.host) Kinetix.State.s
  -> t
