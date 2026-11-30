(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The command M7's demo names: a suite, a policy and a number of attempts.
   Arguments are read with [Sys.argv] — four flags and a choice of two policies
   do not justify a CLI library — and the numbers come from {!Metrics} through
   {!Evaluate}, so the command and a test report the same thing. *)

open Kinetix

let usage =
  "usage: kinetix-eval [--suite s|m|l|mujoco|all] [--attempts N] [--policy random|noop] \
   [--munin]\n\
  \  --suite     the level set to evaluate (default: s)\n\
  \  --attempts  episodes per level (default: 20)\n\
  \  --policy    random draws an action from the space, noop sends zeros\n\
  \  --munin     log the run to a munin store, which `munin runs` then lists\n"

let () =
  let suite_name = ref "s"
  and attempts = ref 20
  and policy = ref "random"
  and munin = ref false in
  let rec parse = function
    | [] -> ()
    | "--suite" :: v :: rest ->
      suite_name := v;
      parse rest
    | "--attempts" :: v :: rest ->
      attempts := int_of_string v;
      parse rest
    | "--policy" :: v :: rest ->
      policy := v;
      parse rest
    | "--munin" :: rest ->
      munin := true;
      parse rest
    | ("--help" | "-h") :: _ ->
      print_string usage;
      exit 0
    | flag :: _ when String.length flag > 1 && flag.[0] = '-' ->
      Printf.eprintf "kinetix-eval: unknown flag %s\n%s" flag usage;
      exit 1
    | arg :: _ ->
      Printf.eprintf "kinetix-eval: unexpected argument %s\n%s" arg usage;
      exit 1
  in
  parse (Array.to_list Sys.argv |> List.tl);
  match Suite.of_name !suite_name with
  | Error message ->
    Printf.eprintf "kinetix-eval: %s\n" message;
    exit 1
  | Ok suite ->
    (match Suite.load suite with
     | Error message ->
       Printf.eprintf "kinetix-eval: %s\n" message;
       exit 1
     | Ok levels ->
       let spec = suite.Suite.spec in
       let params = Params.default Nx.float32 in
       let kind = `Multi_discrete in
       let level0 = levels.(0) in
       let env =
         Env.make
           spec
           ~params
           ~action:kind
           ~observation:`Blind
           ~reset:(Env.Reset.of_level level0)
           ()
       in
       (* [policy] is shadowed by the function below; the name is kept for the
          run's parameters. *)
       let policy_name = !policy in
       let policy _obs key =
         match policy_name with
         | "noop" -> Action.noop kind spec Nx.float32
         | "random" -> Action.sample kind spec Nx.float32 key
         | other ->
           Printf.eprintf "kinetix-eval: %s is not a policy (random or noop)\n" other;
           exit 1
       in
       let result =
         Kinetix_eval.Evaluate.run
           ~attempts:!attempts
           ~on_level:(fun index name level ->
             Printf.printf
               "  %2d %-16s solve_rate=%.2f return=%.2f\n%!"
               index
               name
               (Kinetix_eval.Metrics.solve_rate_of_level level)
               (Array.fold_left
                  (fun a e -> a +. e.Kinetix_eval.Metrics.returns)
                  0.
                  level.Kinetix_eval.Metrics.episodes
                /. Float.of_int (Array.length level.Kinetix_eval.Metrics.episodes)))
           env
           ~policy
           ~suite:suite.Suite.name
           levels
           (Nx.Rng.key 0)
       in
       Format.printf "%a%!" Kinetix_eval.Metrics.pp result;
       let numbers = Kinetix_eval.Metrics.to_assoc result in
       List.iter (fun (key, value) -> Printf.printf "  %s = %.4f\n" key value) numbers;
       (* One session per evaluation, the run's parameters naming what was
          evaluated and the four numbers [Metrics.to_assoc] owns logged at step
          zero: a metric key here is exactly what a dashboard expects, and a
          second definition of "eval/return" is the thing this avoids. *)
       if !munin
       then (
         let store = Munin.Store.open_ () in
         let id =
           Munin.Session.within
             (Munin.Session.start
                ~store
                ~experiment:"kinetix-eval"
                ~params:
                  [ "suite", `String suite.Suite.name
                  ; "attempts", `Int !attempts
                  ; "policy", `String policy_name
                  ]
                ())
             (fun session ->
                List.iter
                  (fun (key, value) ->
                     Munin.Session.log
                       (Munin.Session.metric session ~goal:`Maximize key)
                       ~step:0
                       value)
                  numbers;
                Munin.Session.id session)
         in
         Printf.printf "  munin run %s\n%!" id))
