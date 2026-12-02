(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Result = struct
  type ('s, 'd) t =
    { observation : ('s, 'd) Observation.v
    ; state : ('s, 'd) State.s
    ; reward : (float, 's, 'd) Nx.t
    ; done_ : (float, 's, 'd) Nx.t
    ; info : ('s, 'd) Reward.i
    }
end

module Reset = struct
  type ('s, 'd) t = 'd Nx.Rng.key -> ('s, 'd) State.s

  let fixed s _ = s
  let of_level l _ = l.Level.state
  let sample s k = Sample.sample s k

  let cycle levels k =
    let word = Int32.to_int (Nx.item [] (Nx.cast Nx.int32 (Nx.Rng.to_tensor k))) in
    let i = word mod Array.length levels in
    levels.(i).Level.state
end

type ('s, 'd) t =
  { spec : Spec.t
  ; pairing : Pairing.t
  ; params : ('s, 'd) Params.p
  ; action : Action.kind
  ; observation : Observation.kind
  ; reset : ('s, 'd) Reset.t
  ; auto_reset : bool
  ; step : ('s, 'd) Step.t
    (** The compiled step. It is built here, once, because a program built inside
        the step would be traced and compiled on every call. *)
  }

let make ?(auto_reset = true) spec ~params ~action ~observation ~reset () =
  let pairing = Pairing.create spec in
  { spec
  ; pairing
  ; params
  ; action
  ; observation
  ; reset
  ; auto_reset
  ; step = Step.compile (Step.config spec) pairing params.Params.physics
  }

let spec t = t.spec
let params t = t.params
let action_kind t = t.action
let observation_kind t = t.observation
let auto_reset t = t.auto_reset
let reset_fn t = t.reset

let reset t key =
  let state = t.reset key in
  Observation.get t.observation t.spec state, state

(* A divergence shows in the motion arrays first, and the step derives the rest
   of the state — rotations, joint and thruster caches, manifolds — from them,
   so testing the two containers' position, velocity and angular velocity is
   what the guard needs. The step clips all six every substep, so a value that
   is still not finite here is a world that ran away. *)
let motion_finite (body : ('s, 'd) Body.b) =
  Nx.logical_and
    (Nx.all (Nx.isfinite body.Body.position))
    (Nx.logical_and
       (Nx.all (Nx.isfinite body.Body.velocity))
       (Nx.all (Nx.isfinite body.Body.angular_velocity)))

(* [window] is the [frame_skip] substeps of one environment step.

   The reference runs a fixed-length scan and reduces afterwards, so a terminal
   substep does not cut the window short: every substep is simulated, and the
   step's reward is the *first* substep that scores, because a goal reached on
   substep one of two must not be discounted by the substep after it. A traced
   program cannot index by [argmax] of the flags without holding the window, so
   the reduction is carried instead: [first] is the substep that scores while
   nothing has scored yet, and [sum] is what a window that never scores reports,
   which is zero because a non-zero sparse reward is itself a termination. *)
let window t ~control ~physics state =
  let spec = t.spec in
  let zero = Nx.zeros_like state.State.last_distance in
  let nothing = { Reward.solved = zero; distance = zero } in
  (* A false flag at the world's dtype and device: [0 <> 1]. A host [false]
     would pin a traced step to the host. *)
  let never = Nx.equal_s zero 1. in
  let rec go k (state_k : ('s, 'd) State.s) founded chosen sum info_chosen info_last =
    if k = spec.Spec.frame_skip
    then founded, chosen, sum, info_chosen, info_last, state_k
    else (
      let state_next = Step.run t.step physics state_k control in
      let reward, info = Reward.sparse_and_info ~pairing:t.pairing spec state_next in
      let scores = Nx.not_equal_s reward 0. in
      let first = Nx.logical_and (Nx.logical_not founded) scores in
      let chosen = Nx.where first reward chosen in
      let info_chosen =
        { Reward.solved = Nx.where first info.Reward.solved info_chosen.Reward.solved
        ; distance = Nx.where first info.Reward.distance info_chosen.Reward.distance
        }
      in
      go
        (k + 1)
        state_next
        (Nx.logical_or founded scores)
        chosen
        (Nx.add sum reward)
        info_chosen
        info)
  in
  go 0 state never zero zero nothing nothing

let step t key state action =
  let spec = t.spec in
  let control = Action.process t.action spec state action in
  let physics = t.params.Params.physics in
  let terminated, chosen, sum, info_chosen, info_last, last_state =
    window t ~control ~physics state
  in
  let sparse_selected = Nx.where terminated chosen sum in
  let info =
    { Reward.solved =
        Nx.where terminated info_chosen.Reward.solved info_last.Reward.solved
    ; distance = Nx.where terminated info_chosen.Reward.distance info_last.Reward.distance
    }
  in
  (* The shaping is added once per environment step, from the distance at the
     end of the window, so it does not depend on [frame_skip]. [state]'s last
     distance is the previous step's, which is what the difference is against. *)
  let reward =
    Nx.add sparse_selected (Reward.dense t.params ~last:state.State.last_distance info)
  in
  let timestep = Nx.add_s last_state.State.timestep 1l in
  let over_budget = Nx.greater_equal_s timestep (Int32.of_int spec.Spec.max_timesteps) in
  let finite =
    Nx.logical_and
      (motion_finite last_state.State.polygon)
      (motion_finite last_state.State.circle)
  in
  let done_bool =
    Nx.logical_or terminated (Nx.logical_or (Nx.logical_not finite) over_budget)
  in
  let done_ = Vec2.indicator state.State.last_distance done_bool in
  (* [−1] is the sentinel for "no distance measured yet", so the first step of
     the next episode adds no shaping and a terminal step clears it. *)
  let no_distance = Nx.full_like state.State.last_distance (-1.) in
  let stepped =
    { last_state with
      State.timestep
    ; State.last_distance = Nx.where done_bool no_distance info.Reward.distance
    }
  in
  (* The reset runs on every step, because a traced program cannot skip work;
     its result is selected only where the step ended. The reward, the flag and
     the summary describe the step that ended and are not selected, so only the
     observation and the state are the future. *)
  let fresh = t.reset key in
  let returned =
    if t.auto_reset
    then
      Nx.Ptree.map2
        (State.ptree ())
        (fun _ fresh stepped -> Nx.where done_bool fresh stepped)
        fresh
        stepped
    else stepped
  in
  { Result.observation = Observation.get t.observation spec returned
  ; state = returned
  ; reward
  ; done_
  ; info
  }

(* The eager loop the interface describes, not a scanned program: a caller that
   wants the whole rollout compiled into one graph builds the scan itself. Every
   result is materialised, which is an evaluation's shape and not a training
   loop's. *)
let rollout t key state actions =
  let n = Array.length actions in
  if n = 0
  then [||]
  else (
    (* One split gives every step its own key, so a rollout of a fixed action
       sequence is reproducible from [key] alone. *)
    let keys = Nx.Rng.split_batch ~n key in
    let key_at i = Nx.Rng.of_tensor (Nx.get [ i ] (Nx.Rng.to_tensor keys)) in
    let rec go i state acc =
      if i = n
      then List.rev acc
      else (
        let result = step t (key_at i) state actions.(i) in
        go (i + 1) result.Result.state (result :: acc))
    in
    Array.of_list (go 0 state []))
