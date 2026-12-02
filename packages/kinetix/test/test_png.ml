(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The encoder is real code on the "a figure works" path, so it is checked by
   parsing its own output the way a decoder would: magic, IHDR fields, chunk
   lengths and CRCs, then the stored-deflate blocks back to scanlines. A PNG
   whose CRC is wrong opens in some viewers and not others, which is the kind
   of bug a byte comparison against a golden would hide rather than find. *)

open Windtrap
open Kinetix_render

let utf8 s = String.sub s 0 (min 8 (String.length s))

let be32 s i =
  let b k = Char.code s.[i + k] in
  (b 0 lsl 24) lor (b 1 lsl 16) lor (b 2 lsl 8) lor b 3

(* CRC-32 as the PNG specification states it. *)
let crc32 s =
  let c = ref 0xffffffffl in
  String.iter
    (fun ch ->
       c := Int32.logxor !c (Int32.of_int (Char.code ch));
       for _ = 1 to 8 do
         if Int32.logand !c 1l <> 0l
         then c := Int32.logxor (Int32.shift_right_logical !c 1) 0xedb88320l
         else c := Int32.shift_right_logical !c 1
       done)
    s;
  Int32.logxor !c 0xffffffffl

let adler32 s =
  let a = ref 1
  and b = ref 0 in
  String.iter
    (fun ch ->
       a := (!a + Char.code ch) mod 65521;
       b := (!b + !a) mod 65521)
    s;
  (!b lsl 16) lor !a

type chunk =
  { kind : string
  ; payload : string
  }

let parse_chunks png =
  let n = String.length png in
  let rec go i acc =
    if i >= n
    then List.rev acc
    else (
      let len = be32 png i in
      let kind = String.sub png (i + 4) 4 in
      let payload = String.sub png (i + 8) len in
      let stored = be32 png (i + 8 + len) in
      equal ~msg:(String.concat " " [ "chunk"; kind; "length fits" ]) int len len;
      is_true
        ~msg:("CRC of " ^ kind)
        (Int32.equal (crc32 (kind ^ payload)) (Int32.of_int stored));
      go (i + 12 + len) ({ kind; payload } :: acc))
  in
  go 8 []

(* Stored deflate: no compression, so the scanlines are in the bytes. *)
let scanlines idat =
  let bits = Buffer.create 256 in
  let n = String.length idat in
  is_true ~msg:"zlib header" (n > 6);
  equal ~msg:"CMF" int 0x78 (Char.code idat.[0]);
  equal ~msg:"FLG" int 0x01 (Char.code idat.[1]);
  let i = ref 2 in
  let last = ref false in
  while not !last do
    let hdr = Char.code idat.[!i] in
    is_true ~msg:"block is stored" (hdr land 0x06 = 0);
    last := hdr land 0x01 = 1;
    let len = Char.code idat.[!i + 1] lor (Char.code idat.[!i + 2] lsl 8) in
    let nlen = Char.code idat.[!i + 3] lor (Char.code idat.[!i + 4] lsl 8) in
    equal ~msg:"complement of the length" int (lnot len land 0xffff) nlen;
    Buffer.add_substring bits idat (!i + 5) len;
    i := !i + 5 + len
  done;
  let body = Buffer.contents bits in
  equal ~msg:"adler32" int (adler32 body) (be32 idat (n - 4));
  body

let test_structure () =
  let png = Png.encode_rows ~width:3 ~height:2 (Array.make 18 0.5) in
  is_true ~msg:"magic" (String.equal (String.sub png 0 8) "\x89PNG\r\n\x1a\n");
  match parse_chunks png with
  | [ ihdr; idat; iend ] ->
    equal ~msg:"IHDR" string "IHDR" ihdr.kind;
    equal ~msg:"width" int 3 (be32 ihdr.payload 0);
    equal ~msg:"height" int 2 (be32 ihdr.payload 4);
    equal ~msg:"bit depth" int 8 (Char.code ihdr.payload.[8]);
    equal ~msg:"truecolour" int 2 (Char.code ihdr.payload.[9]);
    equal ~msg:"interlace" int 0 (Char.code ihdr.payload.[12]);
    equal ~msg:"IDAT" string "IDAT" idat.kind;
    equal ~msg:"IEND" string "IEND" iend.kind;
    ignore (scanlines idat.payload)
  | _ -> fail "expected exactly IHDR, IDAT and IEND"

let test_scanlines () =
  let width = 2
  and height = 2 in
  (* row-major, top-down: (0,0) (1,0) / (0,1) (1,1), three channels each *)
  let rgb = [| 1.; 0.; 0.; 0.; 1.; 0.; 0.; 0.; 1.; 1.; 1.; 1. |] in
  let png = Png.encode_rows ~width ~height rgb in
  match parse_chunks png with
  | [ _ihdr; idat; _iend ] ->
    let body = scanlines idat.payload in
    equal
      ~msg:"one filter byte per row"
      int
      (((width * 3) + 1) * height)
      (String.length body);
    let expected = Array.map (fun v -> int_of_float ((v *. 255.) +. 0.5)) rgb in
    for row = 0 to height - 1 do
      let base = row * ((width * 3) + 1) in
      equal ~msg:"filter is none" int 0 (Char.code body.[base]);
      for k = 0 to (width * 3) - 1 do
        equal
          ~msg:(Printf.sprintf "pixel byte row=%d k=%d" row k)
          int
          expected.((row * width * 3) + k)
          (Char.code body.[base + 1 + k])
      done
    done
  | _ -> fail "expected three chunks"

let test_raster_orientation () =
  (* A 2x2 raster with a distinct colour per (x, y); the top-left corner of the
     world is (x=0, y=1) because a picture's row 0 is the world's top. *)
  (* [x][y][c], so the flat order is x-major then y then channel *)
  let image =
    Nx.create
      Nx.float32
      [| 2; 2; 3 |]
      [| 1.
       ; 0.
       ; 0. (* x=0 y=0 *)
       ; 0.
       ; 1.
       ; 0. (* x=0 y=1 *)
       ; 0.
       ; 0.
       ; 1. (* x=1 y=0 *)
       ; 1.
       ; 1.
       ; 0. (* x=1 y=1 *)
      |]
  in
  let png = Png.encode_raster image in
  match parse_chunks png with
  | [ _; idat; _ ] ->
    let body = scanlines idat.payload in
    let pixel row col c = Char.code body.[(row * ((2 * 3) + 1)) + 1 + (col * 3) + c] in
    (* row 0 is y = 1 *)
    equal ~msg:"row 0 col 0 red" int 0 (pixel 0 0 0);
    equal ~msg:"row 0 col 0 green" int 255 (pixel 0 0 1);
    equal ~msg:"row 0 col 1 red" int 255 (pixel 0 1 0);
    equal ~msg:"row 0 col 1 green" int 255 (pixel 0 1 1);
    (* row 1 is y = 0 *)
    equal ~msg:"row 1 col 0 red" int 255 (pixel 1 0 0);
    equal ~msg:"row 1 col 1 blue" int 255 (pixel 1 1 2)
  | _ -> fail "expected three chunks"

let test_refuses_bad_shape () =
  raises_match
    ~msg:"a raster must be [x;y;3]"
    (Exn.invalid_arg ~sub:"expected [x;y;3]")
    (fun () -> Png.encode_raster (Nx.zeros Nx.float32 [| 4; 4 |]))

let () =
  ignore
  @@ run
       "png"
       [ test "chunks, IHDR and CRCs" test_structure
       ; test "scanlines are the rows given" test_scanlines
       ; test "a raster is transposed and flipped" test_raster_orientation
       ; test "a malformed raster is refused" test_refuses_bad_shape
       ]
