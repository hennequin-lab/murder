(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type t =
  | Null
  | Bool of bool
  | Int of int
  | Float of float
  | String of string
  | List of t list
  | Object of (string * t) list

(* {1:printing Printing} *)

(* CPython prints a double with its [repr]: the shortest decimal that reads
   back as that same double. [%.17g] always does, fewer digits often do, so try
   the precisions in order and keep the first that survives the round trip. *)
let max_precision = 17

let shortest_literal x =
  let rec search precision =
    if precision > max_precision
    then Printf.sprintf "%.17g" x
    else (
      let literal = Printf.sprintf "%.*g" precision x in
      if float_of_string literal = x then literal else search (precision + 1))
  in
  search 1

(* [%g] writes [d[.ddd][e±dd]]. CPython's layout instead needs the significant
   digits alone and the position of the decimal point relative to the first of
   them, [decpt]: [1.234e-05] is the digits [1234] at [decpt = -4], since
   0.1234 × 10^-4 is the same number. *)
let digits_and_decpt literal =
  let len = String.length literal in
  let exponent_at =
    let rec find i =
      if i >= len
      then len
      else if literal.[i] = 'e' || literal.[i] = 'E'
      then i
      else find (i + 1)
    in
    find 0
  in
  let mantissa = String.sub literal 0 exponent_at in
  let exponent =
    if exponent_at = len
    then 0
    else int_of_string (String.sub literal (exponent_at + 1) (len - exponent_at - 1))
  in
  let digits = Buffer.create (String.length mantissa) in
  let digits_before_point = ref 0 in
  let point_seen = ref false in
  String.iter
    (fun c ->
       if c = '.'
       then point_seen := true
       else (
         if not !point_seen then incr digits_before_point;
         Buffer.add_char digits c))
    mantissa;
  let digits = Buffer.contents digits in
  let count = String.length digits in
  let leading_zeros = ref 0 in
  while !leading_zeros < count && digits.[!leading_zeros] = '0' do
    incr leading_zeros
  done;
  let digits = String.sub digits !leading_zeros (count - !leading_zeros) in
  digits, !digits_before_point + exponent - !leading_zeros

(* Python writes a number exponentially once its point is this far away from
   the first significant digit; these are the two boundaries of the fixed
   window, so 1e+16 and 1e-05 but 1000000000000000.0 and 0.0001. *)
let last_fixed_decpt = -4
let greatest_fixed_decpt = 16

let exponential_form digits decpt =
  let count = String.length digits in
  let buffer = Buffer.create (count + 8) in
  Buffer.add_char buffer digits.[0];
  if count > 1
  then (
    Buffer.add_char buffer '.';
    Buffer.add_substring buffer digits 1 (count - 1));
  let exponent = decpt - 1 in
  let sign = if exponent < 0 then '-' else '+' in
  Buffer.add_char buffer 'e';
  Buffer.add_char buffer sign;
  Buffer.add_string buffer (Printf.sprintf "%02d" (abs exponent));
  Buffer.contents buffer

let fixed_form digits decpt =
  let count = String.length digits in
  let buffer = Buffer.create (count + 8) in
  if decpt <= 0
  then (
    Buffer.add_string buffer "0.";
    Buffer.add_string buffer (String.make (-decpt) '0');
    Buffer.add_string buffer digits)
  else if decpt >= count
  then (
    Buffer.add_string buffer digits;
    Buffer.add_string buffer (String.make (decpt - count) '0');
    Buffer.add_string buffer ".0")
  else (
    Buffer.add_substring buffer digits 0 decpt;
    Buffer.add_char buffer '.';
    Buffer.add_substring buffer digits decpt (count - decpt));
  Buffer.contents buffer

let float_repr x =
  if Float.is_nan x
  then "nan"
  else if x = Float.infinity
  then "inf"
  else if x = Float.neg_infinity
  then "-inf"
  else (
    let sign = if Float.sign_bit x then "-" else "" in
    let magnitude = Float.abs x in
    if magnitude = 0.
    then sign ^ "0.0"
    else (
      let digits, decpt = digits_and_decpt (shortest_literal magnitude) in
      let body =
        if decpt <= last_fixed_decpt || decpt > greatest_fixed_decpt
        then exponential_form digits decpt
        else fixed_form digits decpt
      in
      sign ^ body))

(* [json.dumps] spells the three non-finite doubles differently from [repr],
   which is what a level file would hold if a simulation ever produced one. *)
let float_literal x =
  if Float.is_nan x
  then "NaN"
  else if x = Float.infinity
  then "Infinity"
  else if x = Float.neg_infinity
  then "-Infinity"
  else float_repr x

let write_string buffer s =
  Buffer.add_char buffer '"';
  String.iter
    (fun c ->
       match c with
       | '"' -> Buffer.add_string buffer "\\\""
       | '\\' -> Buffer.add_string buffer "\\\\"
       | '\b' -> Buffer.add_string buffer "\\b"
       | '\012' -> Buffer.add_string buffer "\\f"
       | '\n' -> Buffer.add_string buffer "\\n"
       | '\r' -> Buffer.add_string buffer "\\r"
       | '\t' -> Buffer.add_string buffer "\\t"
       | c when Char.code c < 0x20 -> Printf.bprintf buffer "\\u%04x" (Char.code c)
       | c -> Buffer.add_char buffer c)
    s;
  Buffer.add_char buffer '"'

let to_string v =
  let buffer = Buffer.create 4096 in
  let rec write = function
    | Null -> Buffer.add_string buffer "null"
    | Bool b -> Buffer.add_string buffer (if b then "true" else "false")
    | Int n -> Buffer.add_string buffer (string_of_int n)
    | Float x -> Buffer.add_string buffer (float_literal x)
    | String s -> write_string buffer s
    | List elements ->
      Buffer.add_char buffer '[';
      List.iteri
        (fun i element ->
           if i > 0 then Buffer.add_string buffer ", ";
           write element)
        elements;
      Buffer.add_char buffer ']'
    | Object members ->
      Buffer.add_char buffer '{';
      List.iteri
        (fun i (name, value) ->
           if i > 0 then Buffer.add_string buffer ", ";
           write_string buffer name;
           Buffer.add_string buffer ": ";
           write value)
        members;
      Buffer.add_char buffer '}'
  in
  write v;
  Buffer.contents buffer

(* {1:parsing Parsing} *)

let fail pos =
  Printf.ksprintf (fun expectation ->
    invalid_arg
      (Printf.sprintf "kinetix: Json.parse: byte %d: expected %s" pos expectation))

type state =
  { text : string
  ; mutable pos : int
  }

(* A NUL starts no token and continues none, so reading it past the end of the
   text makes every scanner fail with its own expectation instead of testing
   the length at each of them. *)
let current st = if st.pos < String.length st.text then st.text.[st.pos] else '\000'
let is_digit c = c >= '0' && c <= '9'

let is_space c =
  match c with
  | ' ' | '\t' | '\n' | '\r' -> true
  | _ -> false

let skip_whitespace st =
  let text = st.text in
  let len = String.length text in
  while st.pos < len && is_space text.[st.pos] do
    st.pos <- st.pos + 1
  done

let starts_with st word =
  let len = String.length word in
  st.pos + len <= String.length st.text && String.sub st.text st.pos len = word

let skip_digits st =
  let text = st.text in
  let len = String.length text in
  let start = st.pos in
  while st.pos < len && is_digit text.[st.pos] do
    st.pos <- st.pos + 1
  done;
  st.pos - start

let parse_number st =
  let start = st.pos in
  if current st = '-' then st.pos <- st.pos + 1;
  let integer_start = st.pos in
  let integer_digits = skip_digits st in
  if integer_digits = 0 then fail st.pos "a digit";
  if integer_digits > 1 && st.text.[integer_start] = '0'
  then fail (integer_start + 1) "the end of the number after a leading '0'";
  (* A fraction or an exponent is what makes a literal a float, and the class is
     kept rather than inferred from the value: [15] and [15.0] are different
     fields of a level and print differently. *)
  let is_float = ref false in
  if current st = '.'
  then (
    is_float := true;
    st.pos <- st.pos + 1;
    if skip_digits st = 0 then fail st.pos "a digit after '.'");
  if current st = 'e' || current st = 'E'
  then (
    is_float := true;
    st.pos <- st.pos + 1;
    if current st = '+' || current st = '-' then st.pos <- st.pos + 1;
    if skip_digits st = 0 then fail st.pos "a digit in the exponent");
  let literal = String.sub st.text start (st.pos - start) in
  if !is_float
  then Float (float_of_string literal)
  else (
    match int_of_string_opt literal with
    | Some n -> Int n
    | None -> fail start "an integer that fits in an int")

let hex_digit c =
  match c with
  | '0' .. '9' -> Char.code c - Char.code '0'
  | 'a' .. 'f' -> Char.code c - Char.code 'a' + 10
  | 'A' .. 'F' -> Char.code c - Char.code 'A' + 10
  | _ -> -1

(* The four hex digits of a [\uXXXX] escape, with the cursor just past the [u]. *)
let parse_hex4 st =
  let start = st.pos in
  let code = ref 0 in
  for i = 0 to 3 do
    let digit = hex_digit (current st) in
    if digit < 0 then fail (start + i) "4 hexadecimal digits";
    code := (!code * 16) + digit;
    st.pos <- st.pos + 1
  done;
  !code

let high_surrogate_min = 0xD800
let high_surrogate_max = 0xDBFF
let low_surrogate_min = 0xDC00
let low_surrogate_max = 0xDFFF
let supplementary_plane_base = 0x10000

(* [\uXXXX] carries UTF-16, so a code point above the BMP arrives as a surrogate
   pair. The level files are ASCII and never take this path, but an unpaired
   surrogate would reach [Uchar.of_int] and raise a message that names neither
   the offset nor the problem. *)
let parse_code_point st =
  let first = parse_hex4 st in
  if first >= low_surrogate_min && first <= low_surrogate_max
  then fail st.pos "a high surrogate before the low one";
  if first < high_surrogate_min || first > high_surrogate_max
  then first
  else (
    let escape_at = st.pos in
    if not (starts_with st "\\u")
    then fail escape_at "a '\\u' escape holding the low surrogate";
    st.pos <- st.pos + 2;
    let low = parse_hex4 st in
    if low < low_surrogate_min || low > low_surrogate_max
    then fail (escape_at + 2) "a low surrogate";
    supplementary_plane_base
    + ((first - high_surrogate_min) lsl 10)
    + (low - low_surrogate_min))

let parse_string st =
  st.pos <- st.pos + 1;
  let buffer = Buffer.create 32 in
  let rec scan () =
    match current st with
    | '"' -> st.pos <- st.pos + 1
    | '\\' ->
      st.pos <- st.pos + 1;
      scan_escape ();
      scan ()
    | c when Char.code c < 0x20 ->
      fail st.pos "a character, or '\"' to close the string (found %C)" c
    | c ->
      Buffer.add_char buffer c;
      st.pos <- st.pos + 1;
      scan ()
  and scan_escape () =
    match current st with
    | ('"' | '\\' | '/') as c ->
      Buffer.add_char buffer c;
      st.pos <- st.pos + 1
    | 'b' ->
      Buffer.add_char buffer '\b';
      st.pos <- st.pos + 1
    | 'f' ->
      Buffer.add_char buffer '\012';
      st.pos <- st.pos + 1
    | 'n' ->
      Buffer.add_char buffer '\n';
      st.pos <- st.pos + 1
    | 'r' ->
      Buffer.add_char buffer '\r';
      st.pos <- st.pos + 1
    | 't' ->
      Buffer.add_char buffer '\t';
      st.pos <- st.pos + 1
    | 'u' ->
      st.pos <- st.pos + 1;
      Buffer.add_utf_8_uchar buffer (Uchar.of_int (parse_code_point st))
    | c -> fail st.pos "an escape character (found %C)" c
  in
  scan ();
  Buffer.contents buffer

let parse_word st word value =
  if not (starts_with st word) then fail st.pos "'%s'" word;
  st.pos <- st.pos + String.length word;
  value

let rec parse_value st =
  skip_whitespace st;
  match current st with
  | '{' -> parse_object st
  | '[' -> parse_list st
  | '"' -> String (parse_string st)
  | 't' -> parse_word st "true" (Bool true)
  | 'f' -> parse_word st "false" (Bool false)
  | 'n' -> parse_word st "null" Null
  | 'N' -> parse_word st "NaN" (Float Float.nan)
  | 'I' -> parse_word st "Infinity" (Float Float.infinity)
  | '-' when starts_with st "-Infinity" ->
    st.pos <- st.pos + String.length "-Infinity";
    Float Float.neg_infinity
  | '-' | '0' .. '9' -> parse_number st
  | c -> fail st.pos "a value (found %C)" c

and parse_list st =
  st.pos <- st.pos + 1;
  skip_whitespace st;
  if current st = ']'
  then (
    st.pos <- st.pos + 1;
    List [])
  else (
    let elements = ref [ parse_value st ] in
    skip_whitespace st;
    while current st = ',' do
      st.pos <- st.pos + 1;
      elements := parse_value st :: !elements;
      skip_whitespace st
    done;
    if current st <> ']' then fail st.pos "',' or ']'";
    st.pos <- st.pos + 1;
    List (List.rev !elements))

and parse_object st =
  st.pos <- st.pos + 1;
  skip_whitespace st;
  if current st = '}'
  then (
    st.pos <- st.pos + 1;
    Object [])
  else (
    let members = ref [ parse_member st ] in
    while current st = ',' do
      st.pos <- st.pos + 1;
      members := parse_member st :: !members
    done;
    if current st <> '}' then fail st.pos "',' or '}'";
    st.pos <- st.pos + 1;
    Object (List.rev !members))

(* Returns with the cursor on the ',' or '}' that follows the member. *)
and parse_member st =
  skip_whitespace st;
  if current st <> '"' then fail st.pos "a member name";
  let name = parse_string st in
  skip_whitespace st;
  if current st <> ':' then fail st.pos "':' after a member name";
  st.pos <- st.pos + 1;
  let value = parse_value st in
  skip_whitespace st;
  name, value

let parse text =
  let st = { text; pos = 0 } in
  let value = parse_value st in
  skip_whitespace st;
  if st.pos < String.length text
  then fail st.pos "the end of the text (found %C)" (current st);
  value

(* {1:accessors Accessors} *)

let kind = function
  | Null -> "null"
  | Bool _ -> "a bool"
  | Int _ -> "an int"
  | Float _ -> "a float"
  | String _ -> "a string"
  | List _ -> "a list"
  | Object _ -> "an object"

let type_error name expected value =
  invalid_arg
    (Printf.sprintf "kinetix: Json.%s: expected %s, got %s" name expected (kind value))

let int = function
  | Int n -> n
  | Float f when Float.is_integer f -> int_of_float f
  | Float f ->
    invalid_arg
      (Printf.sprintf "kinetix: Json.int: expected a whole number, got %s" (float_repr f))
  | value -> type_error "int" "a number" value

let float = function
  | Float f -> f
  | Int n -> float_of_int n
  | value -> type_error "float" "a number" value

let bool = function
  | Bool b -> b
  | value -> type_error "bool" "a bool" value

let list = function
  | List elements -> elements
  | value -> type_error "list" "a list" value

let object_ = function
  | Object members -> members
  | value -> type_error "object_" "an object" value

let find name = function
  | Object members -> List.assoc_opt name members
  | _ -> None

let get name value =
  match find name value with
  | Some member -> member
  | None ->
    invalid_arg
      (Printf.sprintf
         "kinetix: Json.get: no member %S (the value is %s)"
         name
         (kind value))
