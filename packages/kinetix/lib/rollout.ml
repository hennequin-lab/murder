(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx

module Carry = struct
  type ('a, 'd) t =
    { state : ('a, 'd) State.t
    ; alive : 'a
    ; returns : 'a
    ; length : 'a
    ; solved : 'a
    ; goal_distance : 'a
    }
  [@@deriving ptree]

  type ('s, 'd) c = ((float, 's, 'd) Nx.t, 'd) t
  type ('a, 'd) desc = ('a, 'd) t

  module Desc = struct
    type ('a, 'd) t = ('a, 'd) desc

    let walk = walk
  end

  let ptree () = Ptree.instantiate (module Desc)

  let cast dt (t : ('s, 'd) c) =
    { state = State.cast dt t.state
    ; alive = cast dt t.alive
    ; returns = cast dt t.returns
    ; length = cast dt t.length
    ; solved = cast dt t.solved
    ; goal_distance = cast dt t.goal_distance
    }

  let place : type sd dev e. e Placement.t -> (sd, dev) c -> (sd, e) c =
    fun p x -> Ptree.place (module Desc) p x
end

module Outcome = struct
  type ('a, 'd) t =
    { reward : 'a
    ; done_ : 'a
    ; alive : 'a
    ; solved : 'a
    ; distance : 'a
    ; goal_offset : 'a
    ; effort : 'a
    }
  [@@deriving ptree]

  type ('s, 'd) o = ((float, 's, 'd) Nx.t, 'd) t
  type ('a, 'd) desc = ('a, 'd) t

  module Desc = struct
    type ('a, 'd) t = ('a, 'd) desc

    let walk = walk
  end

  let ptree () = Ptree.instantiate (module Desc)

  let cast dt (t : ('s, 'd) o) =
    { reward = cast dt t.reward
    ; done_ = cast dt t.done_
    ; alive = cast dt t.alive
    ; solved = cast dt t.solved
    ; distance = cast dt t.distance
    ; goal_offset = cast dt t.goal_offset
    ; effort = cast dt t.effort
    }

  let place : type sd dev e. e Placement.t -> (sd, dev) o -> (sd, e) o =
    fun p x -> Ptree.place (module Desc) p x
end

let resolve_config config spec =
  match config with
  | Some c -> c
  | None -> Step.config spec

let resolve_pairing pairing spec =
  match pairing with
  | Some p -> p
  | None -> Pairing.create spec

let init ?pairing spec (state : ('s, 'd) State.s) : ('s, 'd) Carry.c =
  let zero = zeros_like state.State.last_distance in
  let one = ones_like state.State.last_distance in
  { Carry.state
  ; alive = one
  ; returns = zero
  ; length = zero
  ; solved = zero
  ; goal_distance = Reward.distance ?pairing spec state
  }

let motion_finite (body : ('s, 'd) Body.b) =
  logical_and
    (all (isfinite body.Body.position))
    (logical_and
       (all (isfinite body.Body.velocity))
       (all (isfinite body.Body.angular_velocity)))

type ('a, 'd) window_carry =
  { state : ('a, 'd) State.t
  ; founded : 'a
  ; chosen : 'a
  ; sum : 'a
  ; info_chosen : ('a, 'd) Reward.t
  ; info_last : ('a, 'd) Reward.t
  }
[@@deriving ptree]

module Window_desc = struct
  type ('a, 'd) t = ('a, 'd) window_carry

  let walk = walk_window_carry
end

let window_ptree () = Ptree.instantiate (module Window_desc)

(* [window] mirrors {!Env}'s substep loop over {!Step.step}: every substep of
   [frame_skip] runs, and the window's sparse reward and summary are those of
   the first substep that scores, or the last substep's summary when none
   scores. Expressing [frame_skip > 1] as a [Rune.scan] traces and differentiates
   {!Step.step} once per environment step instead of [frame_skip] times. *)
let window ~config ~pairing spec ~control ~physics (state : ('s, 'd) State.s) =
  let zero = zeros_like state.State.last_distance in
  let nothing = { Reward.solved = zero; distance = zero } in
  let substep wc =
    let state_next = Step.step config pairing physics wc.state control in
    let reward, info = Reward.sparse_and_info ~pairing spec state_next in
    let scores = not_equal_s reward 0. in
    let was_founded = greater_s wc.founded 0.5 in
    let first = logical_and (logical_not was_founded) scores in
    let chosen = where first reward wc.chosen in
    let info_chosen =
      { Reward.solved = where first info.Reward.solved wc.info_chosen.Reward.solved
      ; distance = where first info.Reward.distance wc.info_chosen.Reward.distance
      }
    in
    let founded = Vec2.indicator zero (logical_or was_founded scores) in
    { state = state_next
    ; founded
    ; chosen
    ; sum = Infix.(wc.sum + reward)
    ; info_chosen
    ; info_last = info
    }
  in
  let init_wc =
    { state
    ; founded = zero
    ; chosen = zero
    ; sum = zero
    ; info_chosen = nothing
    ; info_last = nothing
    }
  in
  let final =
    if spec.Spec.frame_skip <= 1
    then substep init_wc
    else (
      let sub_ticks =
        zeros_at
          (beside state.State.gravity)
          (dtype state.State.gravity)
          [| spec.Spec.frame_skip |]
      in
      let wc, () =
        Rune.scan
          (window_ptree ())
          Ptree.tensor
          Ptree.unit
          (fun wc (_ : (float, 's, 'd) Nx.t) -> substep wc, ())
          ~init:init_wc
          sub_ticks
      in
      wc)
  in
  ( greater_s final.founded 0.5
  , final.chosen
  , final.sum
  , final.info_chosen
  , final.info_last
  , final.state )

let select_state cond a b = Ptree.map2 (State.ptree ()) (fun _ x y -> where cond x y) a b

let step_control
      ?config
      ?pairing
      ?reset
      spec
      (params : ('s, 'd) Params.p)
      (carry : ('s, 'd) Carry.c)
      (control : ('s, 'd) Action.c)
  =
  let config = resolve_config config spec in
  let pairing = resolve_pairing pairing spec in
  let state = carry.Carry.state in
  let physics = params.Params.physics in
  let terminated, chosen, sum, info_chosen, info_last, last_state =
    window ~config ~pairing spec ~control ~physics state
  in
  let sparse_selected = where terminated chosen sum in
  let info =
    { Reward.solved = where terminated info_chosen.Reward.solved info_last.Reward.solved
    ; distance = where terminated info_chosen.Reward.distance info_last.Reward.distance
    }
  in
  let step_reward =
    let open Infix in
    sparse_selected + Reward.dense params ~last:state.State.last_distance info
  in
  let timestep = add_s last_state.State.timestep 1l in
  let over_budget = greater_equal_s timestep (Int32.of_int spec.Spec.max_timesteps) in
  let finite =
    logical_and
      (motion_finite last_state.State.polygon)
      (motion_finite last_state.State.circle)
  in
  let done_bool = logical_or terminated (logical_or (logical_not finite) over_budget) in
  let step_done = Vec2.indicator state.State.last_distance done_bool in
  let no_distance = full_like state.State.last_distance (-1.) in
  let stepped =
    { last_state with
      State.timestep
    ; last_distance = where done_bool no_distance info.Reward.distance
    }
  in
  let was_alive = carry.Carry.alive in
  let alive_bool = greater_s was_alive 0.5 in
  (* [pre_reset] holds the stepped state while the episode is live and freezes
     at the terminal state thereafter, so [goal_offset] describes the step that
     just ran even when [reset] replaces the returned state for the next step. *)
  let pre_reset = select_state alive_bool stepped state in
  let next_state, next_alive =
    match reset with
    | None -> pre_reset, Infix.(was_alive * rsub_s 1. step_done)
    | Some fresh ->
      let after_reset = select_state done_bool fresh stepped in
      select_state alive_bool after_reset state, was_alive
  in
  let reward = Infix.(was_alive * step_reward) in
  let done_ = Infix.(was_alive * step_done) in
  let solved_step = Infix.(was_alive * info.Reward.solved) in
  let goal_distance = where alive_bool info.Reward.distance carry.Carry.goal_distance in
  let next_carry =
    let open Infix in
    { Carry.state = next_state
    ; alive = next_alive
    ; returns = carry.Carry.returns + reward
    ; length = carry.Carry.length + was_alive
    ; solved = maximum carry.Carry.solved solved_step
    ; goal_distance
    }
  in
  let outcome =
    let open Infix in
    { Outcome.reward
    ; done_
    ; alive = was_alive
    ; solved = solved_step
    ; distance = goal_distance
    ; goal_offset = Reward.goal_offset ~pairing spec pre_reset
    ; effort = was_alive * Action.effort state control
    }
  in
  next_carry, outcome

let step ?config ?pairing ?reset spec ~action params (carry : ('s, 'd) Carry.c) act =
  let control = Action.process action spec carry.Carry.state act in
  step_control ?config ?pairing ?reset spec params carry control

(* Build the one-step transition, wrapped in [Rune.remat] when requested. Every
   traced tensor ([params], optional [reset], [carry], [act]) is passed as an
   explicit argument of the rematerialised signature so nothing traced is ever
   captured by its closure. *)
let make_step_fn ~config ~pairing ~remat ~reset spec ~action =
  if not remat
  then fun params carry act -> step ~config ~pairing ?reset spec ~action params carry act
  else (
    match reset with
    | None ->
      let sig_ =
        Ptree.(
          Params.ptree ()
          @-> Carry.ptree ()
          @-> tensor
          @-> returns (pair (Carry.ptree ()) (Outcome.ptree ())))
      in
      let rematted =
        Rune.remat sig_ (fun p c a -> step ~config ~pairing spec ~action p c a)
      in
      fun params carry act -> rematted params carry act
    | Some fresh ->
      let sig_ =
        Ptree.(
          Params.ptree ()
          @-> State.ptree ()
          @-> Carry.ptree ()
          @-> tensor
          @-> returns (pair (Carry.ptree ()) (Outcome.ptree ())))
      in
      let rematted =
        Rune.remat sig_ (fun p r c a -> step ~config ~pairing ~reset:r spec ~action p c a)
      in
      fun params carry act -> rematted params fresh carry act)

let actions ?config ?pairing ?(remat = false) ?reset spec ~action params state0 acts =
  let horizon = (shape acts).(0) in
  if horizon < 1
  then invalid_arg "Rollout.actions: action sequence must have length at least 1";
  let config = resolve_config config spec in
  let pairing = resolve_pairing pairing spec in
  let step_fn = make_step_fn ~config ~pairing ~remat ~reset spec ~action in
  Rune.scan
    (Carry.ptree ())
    Ptree.tensor
    (Outcome.ptree ())
    (fun carry act -> step_fn params carry act)
    ~init:(init ~pairing spec state0)
    acts

let scan
      ?config
      ?pairing
      ?(remat = false)
      ?reset
      spec
      ~action
      ~horizon
      ~carry
      ~out
      ~policy
      ~f
      params
      (state0 : ('s, 'd) State.s)
      init_policy
  =
  if horizon < 1 then invalid_arg "Rollout.scan: horizon must be at least 1";
  let config = resolve_config config spec in
  let pairing = resolve_pairing pairing spec in
  let step_fn = make_step_fn ~config ~pairing ~remat ~reset spec ~action in
  let ticks =
    zeros_at (beside state0.State.gravity) (dtype state0.State.gravity) [| horizon |]
  in
  Rune.scan
    (Ptree.pair (Carry.ptree ()) carry)
    Ptree.tensor
    out
    (fun (env_carry, pol_carry) (_ : (float, 's, 'd) Nx.t) ->
       let pol_carry, act = policy env_carry.Carry.state pol_carry in
       let env_carry, outcome = step_fn params env_carry act in
       (env_carry, pol_carry), f outcome act)
    ~init:(init ~pairing spec state0, init_policy)
    ticks
