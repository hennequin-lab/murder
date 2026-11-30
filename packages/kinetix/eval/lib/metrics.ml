(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type episode =
  { length : float
  ; returns : float
  ; solved : bool
  ; goal_distance : float
  ; timed_out : bool
  }

type level =
  { name : string
  ; episodes : episode array
  }

type t =
  { suite : string
  ; attempts : int
  ; levels : level array
  }

let pp_episode ppf e =
  Format.fprintf
    ppf
    "length=%.0f return=%.3f solved=%b distance=%.3f%s"
    e.length
    e.returns
    e.solved
    e.goal_distance
    (if e.timed_out then " timeout" else "")

let mean xs =
  let n = Array.length xs in
  if n = 0 then Float.nan else Array.fold_left ( +. ) 0. xs /. Float.of_int n

let mean_field f level = mean (Array.map f level.episodes)
let per_level t = Array.map (fun l -> mean_field (fun e -> e.returns) l) t.levels
let mean_return t = mean (per_level t)
let mean_length t = mean (Array.map (fun l -> mean_field (fun e -> e.length) l) t.levels)

let solve_rate_of_level l =
  let n = Array.length l.episodes in
  if n = 0
  then Float.nan
  else
    Float.of_int (Array.fold_left (fun a e -> if e.solved then a + 1 else a) 0 l.episodes)
    /. Float.of_int n

let solve_rate t = mean (Array.map solve_rate_of_level t.levels)

let solve_rate_best_of_k k t =
  mean
    (Array.map
       (fun l ->
          let p = solve_rate_of_level l in
          if Float.is_nan p then p else 1. -. ((1. -. p) ** Float.of_int k))
       t.levels)

let per_level_return t = Array.mapi (fun i l -> l.name, (per_level t).(i)) t.levels

let to_assoc t =
  [ "eval/return", mean_return t
  ; "eval/length", mean_length t
  ; "eval/solve_rate", solve_rate t
  ; "eval/solve_rate_best_of_k", solve_rate_best_of_k t.attempts t
  ]

let of_results ~suite ~attempts results =
  { suite
  ; attempts
  ; levels = Array.of_list (List.map (fun (name, episodes) -> { name; episodes }) results)
  }

let pp ppf t =
  Format.fprintf
    ppf
    "eval %s: %d levels x %d attempts, return=%.3f solve_rate=%.3f length=%.1f@."
    t.suite
    (Array.length t.levels)
    t.attempts
    (mean_return t)
    (solve_rate t)
    (mean_length t)
