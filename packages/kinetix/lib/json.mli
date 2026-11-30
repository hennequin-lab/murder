(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** JSON text: what a level file is written in.

    A Kinetix level file is CPython's [json.dumps] output: one line, no trailing
    newline, [{"k": v, "k2": v2}] with a space after the colon and after the
    comma and none inside the braces. {!to_string} reproduces that layout and
    {!parse} reads it back, which is what makes the round trip of the 74 files
    in [data/levels] testable as a byte comparison.

    The module is internal: it is the schema-free half of {!Level_io}, not a
    general-purpose library, and it needs nothing beyond the standard library. *)

(** {1:value The value} *)

type t =
  | Null
  | Bool of bool
  | Int of int (** a literal written without a decimal point *)
  | Float of float (** a literal written with a decimal point or exponent *)
  | String of string
  | List of t list
  | Object of (string * t) list (** member order is preserved: a round trip needs it *)

(** {1:reading Reading} *)

(** [parse text] is the value [text] encodes.

    The parser is a complete recursive descent over the JSON grammar: objects
    and lists nest, strings take the standard escapes, and whitespace is
    skipped between any two tokens. A number keeps the class it was written in
    — [15] is {!Int}, [15.0] and [1e2] are {!Float} — because the two print
    differently.

    Raises [Invalid_argument] naming the byte offset and what was expected when
    [text] is not exactly one value: [kinetix: Json.parse: byte 4213: expected ',' or '}']. Text after the value is an error too: a file that parses to a
    prefix is not the file the author wrote. *)
val parse : string -> t

(** {1:writing Writing} *)

(** [to_string v] is [v] written as [json.dumps] writes it: [{"k": v}] with a
    space after each colon and comma, [[1, 2]] likewise, members and elements
    in their list order, and no trailing newline.

    A float is written as {!float_repr} spells it, so the digits are CPython's.
    The three non-finite doubles are written [Infinity], [-Infinity] and [NaN],
    as [json.dumps] does and {!parse} reads back. A string escapes a double
    quote, a backslash and every control character; [/] and non-ASCII bytes are
    written as they are. *)
val to_string : t -> string

(** [float_repr x] is CPython's [repr x]: the shortest decimal that reads back
    as the same double, laid out by Python's rule rather than by [%g]'s.

    Write [decpt] for the position of the decimal point relative to the first
    significant digit: [1.234e-05] has digits [1234] and [decpt] [-4]. The form
    is exponential exactly when [decpt <= -4] or [decpt > 16], written
    [d[.ddd]e±XX] with a sign and at least two exponent digits; otherwise it is
    fixed, with [0.] and leading zeros in front when [decpt <= 0], and trailing
    zeros and [.0] behind when [decpt] reaches past the last digit. So [1e+16]
    and [1e-05], but [1000000000000000.0] and [123456789.12345679]. *)
val float_repr : float -> string

(** {1:members Members} *)

(** [find name v] is the value of member [name] of [v], or [None] when [v] is
    not an object or has no such member. The first of two members with the same
    name wins, as it does for a reader that walks the members in order. *)
val find : string -> t -> t option

(** [get name v] is {!find}, raising [Invalid_argument] naming [name] when
    there is no such member. Every field of a level file is mandatory, so a
    reader uses [get] once and reads the field's value directly. *)
val get : string -> t -> t

(** {1:accessors Accessors}

    Each raises [Invalid_argument] naming the expected kind and the one found:
    [kinetix: Json.int: expected a number, got a string]. JSON has a single
    number type, so both numeric classes read as either kind: [int] accepts
    [15.0], [float] accepts [15]. *)

(** [int v] is the integer [v] holds. Raises [Invalid_argument] when [v] holds
    a fraction, or is not a number at all. *)
val int : t -> int

(** [float v] is the number [v] holds. *)
val float : t -> float

(** [bool v] is the boolean [v] holds. *)
val bool : t -> bool

(** [list v] is the elements of the JSON array [v]. *)
val list : t -> t list

(** [object_ v] is the members of the JSON object [v], in written order. *)
val object_ : t -> (string * t) list
