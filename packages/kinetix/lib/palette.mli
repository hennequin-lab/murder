(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The colours, in one place.

    The pixel renderer and the symbolic encoders both read them — the encoders
    use a role as an index — so they live in the core rather than in the
    rendering library. They are numbers, not tensors: a colour is a property of
    the task, not of a world.

    The values are the reference's, on a 0–255 scale. The role table is the
    task's own vocabulary: grey for a body with no role, green for the agent,
    blue for the goal, red for what kills it. A fixated shape is drawn as
    level geometry, grey at 80, unless it has a role; then it takes half its
    role's brightness, so a wall painted green still reads as a wall. *)

(** A colour on the 0–255 scale the reference uses. It is not normalised,
    because a level file, a log line and a figure all quote these numbers. *)
type rgb = float * float * float

(** [num_roles] is 4: no role, agent, goal, hazard. *)
val num_roles : int

(** White, [(255, 255, 255)]. *)
val background : rgb

(** [(80, 80, 80)], the colour of a fixated shape with no role. *)
val fixated : rgb

(** [of_role role] is the colour of a role: [(160,160,160)], [(0,204,0)],
    [(0,102,204)] and [(255,102,102)] for roles 0 to 3. A role outside
    [0 <= role < num_roles] raises [Invalid_argument]: a level that writes one
    is malformed and should say so rather than be drawn grey. *)
val of_role : int -> rgb

(** [of_shape ~role ~inverse_mass] is the colour of a body: {!of_role} for a
    dynamic body, {!fixated} for a fixated one with no role, and half of
    {!of_role} for a fixated one with a role.

    [inverse_mass] is exactly the body's: zero means fixated, which is the
    engine's own test, not a tolerance on a mass. *)
val of_shape : role:int -> inverse_mass:float -> rgb

(** [joint binding] is the colour of a joint's glyph. Binding [-1] — a joint
    whose motor is off, or a fixed joint — is white; bindings 0 to 3 are
    yellow, magenta, cyan and orange, in that order. The index is the motor
    channel, so an agent's action can be read off a frame. *)
val joint : int -> rgb

(** [thruster binding] is the tint of a thruster's glyph, taken from the same
    palette as {!joint} but starting at the first colour: a thruster's binding
    addresses its own table, not the joints'. *)
val thruster : int -> rgb

(** [to_array (r, g, b)] is [[|r; g; b|]] on the 0–255 scale, which is the
    layout a channel of the pixel rasteriser wants. *)
val to_array : rgb -> float array

(** [normalize (r, g, b)] is the same colour in [[0;1]], which is what a
    drawing backend that works in linear RGB wants. The conversion is
    [c / 255] per channel. *)
val normalize : rgb -> float * float * float
