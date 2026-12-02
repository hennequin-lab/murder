(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The level sets, and the suites an evaluation names.

    Kinetix ships three sets of handmade levels — ten at [s]'s capacity,
    twenty-four at [m]'s, forty at [l]'s — and the papers report on them
    separately and on the seven MuJoCo ports inside the largest one. A *suite*
    is a named list of levels at one capacity, which is what an evaluation
    actually takes: one capacity, one parameter set, one policy, many levels.

    The names are the reference's own, so a number in a report can be traced
    back to a file. A suite is a description, not a value: {!load} is what puts
    the levels in memory, and a caller that wants to filter keeps the names. *)

type t =
  { name : string (** the suite's name, as a report writes it. *)
  ; spec : Spec.t
  ; levels : string list
    (** level names, without the directory and without [.json], in the
        order the reference evaluates them. The order matters for a plot
        and not for a mean. *)
  }

(** [pp ppf t] formats the name, the capacity and the level count. *)
val pp : Format.formatter -> t -> unit

(** [of_name s] is the suite a config file names, or [Error message] listing
    the names:

    - [s], [m], [l] — the three sets, at their own capacities;
    - [mujoco] — the seven [mjc_*] levels of the large set, which are the
      MuJoCo ports the transfer results are reported on;
    - [all] — every level, at [l]'s capacity, so that one capacity runs all 74.

    The [all] suite needs {!Level_io.expand}, because a small level's slots mean
    something different at a larger capacity — the entity indices shift when
    the polygon capacity grows. *)
val of_name : string -> (t, string) result

(** [all] is every suite, in the order a report tabulates them. *)
val all : t list

(** [data_dir] is the directory the level files live in; see
    {!Level_io.data_dir}. *)
val data_dir : string

(** [load ?data_dir suite] is the suite's levels, read from [data_dir] (by
    default {!data_dir}), each expanded to the suite's capacity and each
    carrying the suite's parameters replaced by the level's own.

    [Error message] names the first level that could not be read and what was
    wrong with it. It is a result rather than an exception because a missing
    data directory is a deployment problem, not a programming error: a caller
    that only wants a smoke test should be able to say so.

    All the levels of a suite share one capacity by construction — that is what
    a suite *is* — so the result is an array and not a list of heterogeneous
    levels. *)
val load
  :  ?data_dir:string
  -> t
  -> ((Nx.float32_elt, Nx.host) Level.lvl array, string) result
