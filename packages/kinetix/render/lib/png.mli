(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** PNG, written here and read by everything else.

    A figure, a README and a paper all take a PNG, and this package will not
    depend on an image library to produce one. The encoder is the smallest
    thing that is still a valid PNG: one 8-bit RGB image, no interlacing, no
    palette, and deflate in *stored* blocks — uncompressed, so a still is about
    three times the size a zlib-compressed one would be and a fixed number of
    bytes per pixel.

    That is a deliberate trade, not an oversight. Compression buys file size,
    which does not matter for the tens of stills a report contains, and costs
    either a dependency (`camlzip`, `decompress`) or a deflate implementation
    with a Huffman stage and a match finder. If it ever matters, the place to
    change is this file: the interface is bytes in, bytes out. *)

(** [encode_raster image] is the PNG of a rasteriser image: shape [[x; y; 3]]
    with values in [[0;1]], the layout {!Kinetix.Pixel.render} returns.

    The encoder transposes and flips it into the row order a PNG (and every
    viewer) expects — row [0] is the world's top, columns run along [+x] — so
    that a caller never has to know about the rasteriser's axis order. Values
    are clamped and rounded; a caller holding a 0–255 image divides by 255.

    The result is a complete file, magic bytes included, so a test can compare
    it byte for byte.

    Raises [Invalid_argument] when the shape is not [[x;y;3]]. *)
val encode_raster : (float, 's, Nx.host) Nx.t -> string

(** [save_raster path image] writes {!encode_raster} to [path], creating the
    parent directory.

    Raises [Sys_error] if the file cannot be written. *)
val save_raster : string -> (float, 's, Nx.host) Nx.t -> unit

(** [encode_rows ~width ~height rgb] is the PNG of a block of rows, top-down,
    row-major, three channels per pixel, values in [[0;1]]. It is the layer
    under {!encode_raster} and the one a test can check against a known-good
    file without building a tensor.

    Raises [Invalid_argument] if [Array.length rgb <> width * height * 3]. *)
val encode_rows : width:int -> height:int -> float array -> string
