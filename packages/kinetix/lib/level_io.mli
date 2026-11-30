(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Reading and writing a level in Kinetix's own encoding.

    A Kinetix level file is a [flax.serialization] dump of three objects —
    [env_state], [env_params], [static_env_params] — written as JSON. Every
    array and every tuple is an *object keyed by stringified index*, not a JSON
    array, so a 12×1 velocity is [{"0": 0.0}]. Nested records keep their names.
    This module reads and writes that encoding exactly, because the 74 levels
    in [data/levels] are the task set and a reader that could not read them
    would be a new format wearing the old name.

    {b What a read normalises.} Three fields of a file are advisory and are
    replaced on read, because the reference replaces them too:

    - [collision_matrix] is discarded and recomputed from the joints
      ({!State.collision_matrix}), so a file cannot claim an inconsistent one;
    - [screen_dim], [downscale] and [max_timesteps] are replaced by the
      capacity's own, so two levels of the same size always produce the same
      shaped observation;
    - [polygon_highlighted] and [circle_highlighted] are cleared: they are the
      editor's selection, not the level.

    Everything else is read as it is written, including the redundant
    per-joint [motor_binding] and per-thruster [thruster_binding] fields,
    which are written as zero and ignored by the engine.

    {b Why the file needs no Python.} The dump's only exotic feature is its
    index-keyed objects; there is no pickle, no zlib and no binary blob. A
    reader is a JSON parser and a schema, and {!read} is exactly that, so the
    level set is usable from a checkout with no Python interpreter in sight. *)

(** {1:reading Reading} *)

(** [read_string dtype text] is the level [text] encodes, its numbers stored at
    [dtype]. The shipped files are [Nx.float32], the dtype the level sets were
    recorded at.

    Raises [Invalid_argument] with a message naming the file's field and the
    problem when the text is not a level this module understands: a missing
    field, a shape that disagrees with [num_polygons], an index out of range.
    A partially read level would step as something the author never wrote, so
    there is no lenient mode.

    The result has been through {!Level.validate}; a level whose stored mass
    disagrees with its geometry is still readable (files do drift) but
    {!read} records no warning of its own: a caller that cares calls it. *)
val read_string : (float, 's) Nx.dtype -> string -> ('s, Nx.host) Level.lvl

(** [read dtype path] is {!read_string} of the file at [path].

    Raises [Sys_error] if the file cannot be read, and [Invalid_argument] as
    {!read_string} does. *)
val read : (float, 's) Nx.dtype -> string -> ('s, Nx.host) Level.lvl

(** {1:writing Writing} *)

(** [write_string l] is the JSON text of [l], in the reference's encoding and
    with the reference's field order. Two levels that differ only in their
    dtype write the same bytes when their numbers survive the cast, which is
    what makes a round trip testable as a string comparison. *)
val write_string : ('s, Nx.host) Level.lvl -> string

(** [write path l] writes {!write_string} of [l] to [path], creating the parent
    directory if it does not exist.

    Raises [Sys_error] if the file cannot be written. *)
val write : string -> ('s, Nx.host) Level.lvl -> unit

(** {1:expand Capacity changes} *)

(** [expand l spec] is [l] re-homed into a larger (or equal) capacity: the
    existing slots keep their order, the new ones are inactive, and every
    unified shape index that pointed at a circle is shifted by the difference
    in [num_polygons].

    This is the reference's [expand_env_state], and it exists because the way
    to compare levels of different sizes is to run them at the largest one.
    [spec] must not shrink a container; a smaller capacity raises
    [Invalid_argument] naming the container and the two counts. *)
val expand : ('s, Nx.host) Level.lvl -> Spec.t -> ('s, Nx.host) Level.lvl

(** {1:reference fixtures} *)

(** [data_dir] is the directory the bundled level sets live in, relative to the
    package. It is resolved from the executable's directory, so it works in a
    checkout and in an installed tree; a caller that moves the data passes its
    own path instead.

    The sets are the reference's: 10 levels at [s]'s capacity, 24 at [m]'s, 40
    at [l]'s, under [s/], [m/] and [l/]. They are Kinetix's own content, MIT
    licensed, and [data/LICENSE.kinetix] records that. *)
val data_dir : string
