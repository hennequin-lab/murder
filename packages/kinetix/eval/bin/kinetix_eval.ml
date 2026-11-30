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
  "usage: kinetix-eval [--suite s|m|l|mujoco|all] [--attempts N] [--policy random|noop]\n\
  \  --suite     the level set to evaluate (default: s)\n\
  \  --attempts  episodes per level (default: 20)\n\
  \  --policy    random draws an action from the space, noop sends zeros\n"

let () =
  let suite_name = ref "s"
  and attempts = ref 20
  and policy = ref "random" in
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
       let policy _obs key =
         match !policy with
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
       List.iter
         (fun (key, value) -> Printf.printf "  %s = %.4f\n" key value)
         (Kinetix_eval.Metrics.to_assoc result))
