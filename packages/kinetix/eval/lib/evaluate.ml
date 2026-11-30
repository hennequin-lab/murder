(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* An evaluation is host code: [Env.step] returns tensors, and the loop reads
   the four scalars it needs with [Nx.item]. That is the point of a scripted
   evaluation ([doc/plan.md] §M7); a batched one is a caller's own vmap over
   [Env.step], reported through [Metrics.of_results]. *)

let default_attempts = 20

(* A level is a state and its parameters, never a name ([Kinetix.Level]), so a
   result labels its levels by position and [on_level] hands the index over as
   well. *)
let level_name index = Printf.sprintf "level_%d" index

(* [episode env ~policy key state] is one episode from [state], which must be a
   fresh state (timestep zero, [last_distance] the sentinel). The policy is a
   function of the observation and a key, so it can be a scripted controller, a
   uniform draw or a model's argmax without this module knowing which. *)
let episode env ~policy key state =
  let spec = Kinetix.Env.spec env in
  let observation =
    Kinetix.Observation.get (Kinetix.Env.observation_kind env) spec state
  in
  let rec loop t returns solved state observation =
    let step_key = Nx.Rng.fold_in key t in
    let action = policy observation step_key in
    let result = Kinetix.Env.step env step_key state action in
    let returns = returns +. Nx.item [] result.Kinetix.Env.Result.reward in
    let info = result.Kinetix.Env.Result.info in
    let solved = solved || Nx.item [] info.Kinetix.Reward.solved <> 0. in
    let distance = Nx.item [] info.Kinetix.Reward.distance in
    let ended = Nx.item [] result.Kinetix.Env.Result.done_ <> 0. in
    let length = t + 1 in
    if ended
    then
      { Metrics.length = Float.of_int length
      ; returns
      ; solved
      ; goal_distance = distance
      ; timed_out = length >= spec.Kinetix.Spec.max_timesteps && not solved
      }
    else
      loop
        length
        returns
        solved
        result.Kinetix.Env.Result.state
        result.Kinetix.Env.Result.observation
  in
  loop 0 0. false state observation

let run ?(attempts = default_attempts) ?on_level env ~policy ~suite levels key =
  (* One key per attempt, then each level folds its index in, so two levels'
     attempts never share a stream. *)
  let attempt_keys = Nx.Rng.split ~n:attempts key in
  let results =
    Array.to_list
      (Array.mapi
         (fun index level ->
            let name = level_name index in
            let episodes =
              Array.map
                (fun attempt ->
                   let episode_key = Nx.Rng.fold_in attempt index in
                   episode env ~policy episode_key level.Kinetix.Level.state)
                attempt_keys
            in
            let level_result : Metrics.level = { name; episodes } in
            (match on_level with
             | Some report -> report index name level_result
             | None -> ());
            name, episodes)
         levels)
  in
  Metrics.of_results ~suite ~attempts results
