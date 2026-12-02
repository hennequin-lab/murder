(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let chunk kind payload =
  let n = String.length payload in
  let out = Buffer.create (n + 12) in
  Buffer.add_char out (Char.chr ((n lsr 24) land 0xff));
  Buffer.add_char out (Char.chr ((n lsr 16) land 0xff));
  Buffer.add_char out (Char.chr ((n lsr 8) land 0xff));
  Buffer.add_char out (Char.chr (n land 0xff));
  Buffer.add_string out kind;
  Buffer.add_string out payload;
  let crc = ref 0xffffffffl in
  let poly = 0xedb88320l in
  let byte c =
    crc := Int32.logxor !crc (Int32.of_int c);
    for _ = 1 to 8 do
      if Int32.logand !crc 1l <> 0l
      then crc := Int32.logxor (Int32.shift_right_logical !crc 1) poly
      else crc := Int32.shift_right_logical !crc 1
    done
  in
  (* The CRC covers the chunk type and its data, not the length. *)
  String.iter (fun c -> byte (Char.code c)) (kind ^ payload);
  let c = Int32.logxor !crc 0xffffffffl in
  Buffer.add_char
    out
    (Char.chr (Int32.to_int (Int32.logand (Int32.shift_right_logical c 24) 0xffl)));
  Buffer.add_char
    out
    (Char.chr (Int32.to_int (Int32.logand (Int32.shift_right_logical c 16) 0xffl)));
  Buffer.add_char
    out
    (Char.chr (Int32.to_int (Int32.logand (Int32.shift_right_logical c 8) 0xffl)));
  Buffer.add_char out (Char.chr (Int32.to_int (Int32.logand c 0xffl)));
  Buffer.contents out

let adler32 s =
  let a = ref 1
  and b = ref 0 in
  String.iter
    (fun c ->
       a := (!a + Char.code c) mod 65521;
       b := (!b + !a) mod 65521)
    s;
  Int32.logor (Int32.shift_left (Int32.of_int !b) 16) (Int32.of_int !a)

let be32 n =
  let b = Bytes.create 4 in
  Bytes.set b 0 (Char.chr ((n lsr 24) land 0xff));
  Bytes.set b 1 (Char.chr ((n lsr 16) land 0xff));
  Bytes.set b 2 (Char.chr ((n lsr 8) land 0xff));
  Bytes.set b 3 (Char.chr (n land 0xff));
  Bytes.unsafe_to_string b

(* Stored deflate blocks: a zlib header, then at most 65535 literal bytes per
   block, each block introduced by its final-bit and length. *)
let deflate_stored payload =
  let n = String.length payload in
  let out = Buffer.create (n + (n / 65535 * 5) + 16) in
  Buffer.add_char out '\x78';
  Buffer.add_char out '\x01';
  let i = ref 0 in
  while !i < n do
    let len = min 65535 (n - !i) in
    let final = if !i + len >= n then 1 else 0 in
    Buffer.add_char out (Char.chr final);
    Buffer.add_char out (Char.chr (len land 0xff));
    Buffer.add_char out (Char.chr ((len lsr 8) land 0xff));
    let nlen = lnot len land 0xffff in
    Buffer.add_char out (Char.chr (nlen land 0xff));
    Buffer.add_char out (Char.chr ((nlen lsr 8) land 0xff));
    Buffer.add_substring out payload !i len;
    i := !i + len
  done;
  Buffer.add_string out (be32 (Int32.to_int (adler32 payload)));
  Buffer.contents out

let encode_rows ~width ~height rgb =
  if Array.length rgb <> width * height * 3
  then
    invalid_arg
      (Printf.sprintf
         "kinetix: Png.encode_rows: %d floats for %dx%dx3"
         (Array.length rgb)
         width
         height);
  let raw = Buffer.create (((width * 3) + 1) * height) in
  let clamp x =
    let v = (x *. 255.) +. 0.5 in
    if v <= 0. then 0 else if v >= 255. then 255 else int_of_float v
  in
  for row = 0 to height - 1 do
    Buffer.add_char raw '\x00';
    (* filter: none *)
    for col = 0 to width - 1 do
      let k = ((row * width) + col) * 3 in
      for c = 0 to 2 do
        Buffer.add_char raw (Char.chr (clamp rgb.(k + c)))
      done
    done
  done;
  (* 8 bits, truecolour, deflate, adaptive filtering, no interlace. *)
  let ihdr = String.concat "" [ be32 width; be32 height; "\x08\x02\x00\x00\x00" ] in
  let body = deflate_stored (Buffer.contents raw) in
  String.concat
    ""
    [ "\x89PNG\r\n\x1a\n"; chunk "IHDR" ihdr; chunk "IDAT" body; chunk "IEND" "" ]

let encode_raster image =
  let sx, sy, _ =
    match Nx.shape image with
    | [| a; b; c |] -> a, b, c
    | s ->
      invalid_arg
        (Printf.sprintf
           "kinetix: Png.encode_raster: expected [x;y;3], got [%s]"
           (String.concat ";" (Array.to_list (Array.map string_of_int s))))
  in
  let a = Nx.to_array image in
  let rgb = Array.make (sx * sy * 3) 0. in
  for x = 0 to sx - 1 do
    for y = 0 to sy - 1 do
      (* row 0 is the world's top: flip y; columns run along +x *)
      let row = sy - 1 - y in
      let k = ((row * sx) + x) * 3 in
      let i = ((x * sy) + y) * 3 in
      for c = 0 to 2 do
        rgb.(k + c) <- a.(i + c)
      done
    done
  done;
  encode_rows ~width:sx ~height:sy rgb

let save_raster path image =
  let dir = Filename.dirname path in
  if not (Sys.file_exists dir) then Sys.mkdir dir 0o755;
  Out_channel.with_open_bin path (fun oc ->
    Out_channel.output_string oc (encode_raster image))
