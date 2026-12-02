(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* M7's acceptance. The four claims the plan states are three about the
   reduction and one about the loop, so the file is in that order: a hand-built
   table pins the means (over levels, not attempts), [best_of_k] and the keys a
   tracked run logs; then a real level pins the loop (a scripted controller that
   solves it reports [solve_rate = 1]); then a seeded random run pins that the
   same seed is the same numbers.

   The reduction is tested on made-up episodes rather than on a level, because
   the arithmetic is what is being checked and a level's return is the physics'
   business: a test that mixed the two would fail when the engine changed and
   say nothing about the mean. *)

open Windtrap
open Kinetix
open Kinetix_eval

let near msg want got =
  is_true
    ~msg:(Printf.sprintf "%s: want %.7g, got %.7g" msg want got)
    (Float.abs (got -. want) <= 1e-9)

let episode ?(solved = false) ?(returns = -1.) ?(length = 4.) () : Metrics.episode =
  { length; returns; solved; goal_distance = 0.; timed_out = not solved }

(* Two levels of unequal attempt counts, which is what makes the two candidate
   reductions differ: level "a" solves half of its two attempts and level "c"
   solves none of its one.

   | | attempts | solved | return |
   | --- | ---: | ---: | ---: |
   | a | 2 | 1 | +1, -1 |
   | c | 1 | 0 | -1 |

   The mean over levels is [(0 + -1) / 2 = -0.5]; the mean over attempts would
   be [(1 - 1 - 1) / 3 = -1/3], and the solve rates are [0.25] against
   [1/4] — the same number by coincidence here, so the return is the one that
   tells them apart. *)
let toy () =
  Metrics.of_results
    ~suite:"toy"
    ~attempts:2
    [ "a", [| episode ~solved:true ~returns:1. (); episode () |]; "c", [| episode () |] ]

(* The reduction the module does *not* do, written out so that the test can say
   which of the two it is checking. An attempt-weighted mean is the thing a
   reader assumes and it is wrong for a suite whose levels are attempted a
   different number of times. *)
let mean_return_attempt_weighted (t : Metrics.t) =
  let total = ref 0.
  and count = ref 0 in
  Array.iter
    (fun (l : Metrics.level) ->
       Array.iter
         (fun (e : Metrics.episode) ->
            total := !total +. e.returns;
            incr count)
         l.episodes)
    t.Metrics.levels;
  !total /. Float.of_int !count

let test_means () =
  let t = toy () in
  near "return is the mean over levels, not over attempts" (-0.5) (Metrics.mean_return t);
  near
    "and it is not the attempt-weighted mean"
    (-1. /. 3.)
    (mean_return_attempt_weighted t);
  near "length is the mean over levels" 4. (Metrics.mean_length t);
  near "solve_rate is the mean over levels" 0.25 (Metrics.solve_rate t);
  near
    "a level's own rate is its solved fraction"
    0.5
    (Metrics.solve_rate_of_level t.Metrics.levels.(0));
  (* An empty evaluation has no answer; [0] would look like a failure. *)
  let empty = Metrics.of_results ~suite:"empty" ~attempts:1 [] in
  is_true ~msg:"an empty suite's return is nan" (Float.is_nan (Metrics.mean_return empty));
  is_true ~msg:"and its solve rate too" (Float.is_nan (Metrics.solve_rate empty))

let test_best_of_k () =
  let t = toy () in
  near
    "best_of_1 recovers the solve rate"
    (Metrics.solve_rate t)
    (Metrics.solve_rate_best_of_k 1 t);
  (* [1 - (1 - p)^k] averaged over the levels: [(0.75 + 0) / 2]. *)
  near "best_of_2 is the plug-in estimate" 0.375 (Metrics.solve_rate_best_of_k 2 t)

let test_keys () =
  let assoc = Metrics.to_assoc (toy ()) in
  let keys = List.map fst assoc in
  is_true ~msg:"a tracked run logs four keys" (List.length keys = 4);
  List.iter
    (fun key ->
       is_true
         ~msg:(Printf.sprintf "%s starts with eval/" key)
         (String.length key > 5 && String.sub key 0 5 = "eval/"))
    keys;
  List.iter
    (fun k ->
       is_true ~msg:(Printf.sprintf "eval/%s is logged" k) (List.mem ("eval/" ^ k) keys))
    [ "return"; "length"; "solve_rate"; "solve_rate_best_of_k" ]

(* {1 The loop} *)

let suite_of name =
  match Suite.of_name name with
  | Ok s -> s
  | Error message -> failf "%s" message

let levels_of name =
  let suite = suite_of name in
  match Suite.load suite with
  | Ok levels -> suite, levels
  | Error message -> failf "%s" message

let env_for suite level =
  Env.make
    suite.Suite.spec
    ~params:(Params.default Nx.float32)
    ~action:`Multi_discrete
    ~observation:`Blind
    ~reset:(Env.Reset.of_level level)
    ()

(* [s/h2_one_wheel_car]: drive motor channel 0 forward and the one-wheeled car
   reaches its goal in a few dozen steps; the same channel backwards, or no
   action at all, runs out the budget. The category table is [Multi_discrete]'s
   — 0 off, 1 forward, 2 backward — and the channels are the motors first, so
   component 0 is the wheel. *)
let scripted () =
  let suite, levels = levels_of "s" in
  let level = levels.(2) in
  let action =
    Nx.create
      Nx.float32
      [| Spec.num_actions suite.Suite.spec |]
      [| 1.; 0.; 0.; 0.; 0.; 0. |]
  in
  let env = env_for suite level in
  let policy _ _ = action in
  suite, levels, level, env, policy

let test_scripted () =
  let suite, _, level, env, policy = scripted () in
  let one = Evaluate.episode env ~policy (Nx.Rng.key 0) level.Level.state in
  is_true ~msg:"the scripted controller solves the level" one.Metrics.solved;
  is_true ~msg:"and it does not solve it by timing out" (not one.timed_out);
  is_true
    ~msg:(Printf.sprintf "and it takes more than one step (%.0f)" one.Metrics.length)
    (one.Metrics.length > 1.);
  let t =
    Evaluate.run
      env
      ~attempts:3
      ~policy
      ~suite:suite.Suite.name
      [| level |]
      (Nx.Rng.key 0)
  in
  near "a solved level reports solve_rate = 1" 1. (Metrics.solve_rate t);
  near "and its return is the episode's" one.Metrics.returns (Metrics.mean_return t);
  near "and its length is the episode's" one.Metrics.length (Metrics.mean_length t);
  near
    "and best_of_k agrees with solve_rate at k = 1"
    (Metrics.solve_rate t)
    (Metrics.solve_rate_best_of_k 1 t)

(* {1 The seed}

   The same key twice is the same numbers, exactly: [Evaluate.run] derives each
   attempt's key from the run's key and the level's index, so nothing in the
   pipeline is a host random source. Two levels of [l] and two attempts each is
   a few thousand compiled steps and is enough to catch an unseeded draw. *)
let test_seeded () =
  let suite, levels = levels_of "l" in
  let levels = Array.sub levels 0 2 in
  let env = env_for suite levels.(0) in
  let policy _ key = Action.sample `Multi_discrete suite.Suite.spec Nx.float32 key in
  let run () =
    Evaluate.run env ~attempts:2 ~policy ~suite:suite.Suite.name levels (Nx.Rng.key 7)
  in
  let first = Metrics.to_assoc (run ())
  and second = Metrics.to_assoc (run ()) in
  List.iter2
    (fun (key, a) (key', b) ->
       is_true
         ~msg:(Printf.sprintf "%s: the two runs log different keys" key)
         (String.equal key key');
       is_true ~msg:(Printf.sprintf "%s: %.17g against %.17g" key a b) (Float.equal a b))
    first
    second

let () =
  ignore
  @@ run
       "metrics"
       [ test "the means are over levels, not attempts" test_means
       ; test "best_of_k is the plug-in estimate" test_best_of_k
       ; test "a tracked run logs eval/ keys and only those" test_keys
       ; test "a scripted controller reports solve_rate = 1" test_scripted
       ; test "a fixed seed reproduces a random policy exactly" test_seeded
       ]
