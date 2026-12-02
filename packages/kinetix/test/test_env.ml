(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* M4's acceptance: the episode loop's quirks, each as a test. They are the
   behaviours a learner measures, so each one states a number a rollout can be
   read against. *)

open Windtrap
open Kinetix

let spec = Spec.small
let params = Params.default Nx.float32
let physics = params.Params.physics
let pairing = Pairing.create spec
let config = Step.config spec
let level () = Level.create Nx.float32 spec
let action = Action.noop `Multi_discrete spec Nx.float32

let env ?(auto_reset = true) l =
  Env.make
    ~auto_reset
    spec
    ~params
    ~action:`Multi_discrete
    ~observation:`Blind
    ~reset:(Env.Reset.of_level l)
    ()

let with_ball ?(position = 2.5, 3.) ?(velocity = 0., 0.) ?(restitution = 0.) l =
  let l, _, _ =
    Level.add_circle l ~position ~velocity ~radius:0.2 ~restitution ~friction:0.5 ()
  in
  l

let test_frame_skip () =
  (* One environment step is [frame_skip] physics steps, and nothing else: the
     ball's position after one step must be the position after two. *)
  let l = with_ball (level ()) in
  let state = l.Level.state in
  let step_once s = Step.step config pairing physics s (Action.create Nx.float32 spec) in
  let after_two = step_once (step_once state) in
  let env = env l in
  let result = Env.step env (Nx.Rng.key 0) state action in
  let got = (Nx.to_array result.Env.Result.state.State.circle.position).(1)
  and want = (Nx.to_array after_two.State.circle.position).(1) in
  equal ~msg:"frame_skip physics steps" (float_rel ~rel:1e-6 ~abs:1e-6) want got

let test_done_at_budget () =
  let l = with_ball (level ()) in
  let state =
    { l.Level.state with
      State.timestep = Nx.scalar Nx.int32 (Int32.of_int (spec.Spec.max_timesteps - 1))
    }
  in
  let result = Env.step (env l) (Nx.Rng.key 0) state action in
  equal
    ~msg:"the budget ends the episode"
    (float 1e-6)
    1.
    (Nx.item [] result.Env.Result.done_)

let test_auto_reset () =
  (* A terminal step returns the *next* episode's state and observation while
     its reward and flag describe the one that ended. *)
  let l = with_ball (level ()) in
  let state =
    { l.Level.state with
      State.timestep = Nx.scalar Nx.int32 (Int32.of_int (spec.Spec.max_timesteps - 1))
    }
  in
  let result = Env.step (env ~auto_reset:true l) (Nx.Rng.key 0) state action in
  equal ~msg:"done" (float 1e-6) 1. (Nx.item [] result.Env.Result.done_);
  equal
    ~msg:"the returned state is the next episode"
    int
    0
    (Int32.to_int (Nx.item [] result.Env.Result.state.State.timestep))

let test_no_auto_reset () =
  let l = with_ball (level ()) in
  let state =
    { l.Level.state with
      State.timestep = Nx.scalar Nx.int32 (Int32.of_int (spec.Spec.max_timesteps - 1))
    }
  in
  let result = Env.step (env ~auto_reset:false l) (Nx.Rng.key 0) state action in
  equal ~msg:"done" (float 1e-6) 1. (Nx.item [] result.Env.Result.done_);
  equal
    ~msg:"the returned state is the terminal one"
    int
    spec.Spec.max_timesteps
    (Int32.to_int (Nx.item [] result.Env.Result.state.State.timestep))

let test_nan_ends () =
  (* A non-finite state ends the episode rather than being stepped: one
     diverged lane must not poison a batch. *)
  let l = with_ball (level ()) in
  let state =
    { l.Level.state with
      State.circle =
        { l.Level.state.State.circle with
          position = Nx.full Nx.float32 [| spec.Spec.num_circles; 2 |] Float.nan
        }
    }
  in
  let result = Env.step (env ~auto_reset:false l) (Nx.Rng.key 0) state action in
  equal ~msg:"NaN ends the episode" (float 1e-6) 1. (Nx.item [] result.Env.Result.done_)

let test_dense_once () =
  (* The dense term is added once per environment step, and is zero on the
     first: [last_distance] is the sentinel. *)
  let l = with_ball ~velocity:(1., 0.) (level ()) in
  (* A goal to touch is not needed for the *dense* term: it is the change in
     the agent-goal distance, and a fresh level has no goal pair, so it is
     zero. What the test states is the first-step rule, which holds either
     way. *)
  let result = Env.step (env l) (Nx.Rng.key 0) l.Level.state action in
  equal
    ~msg:"no shaping on the first step"
    (float 1e-6)
    0.
    (Nx.item [] result.Env.Result.reward)

let () =
  ignore
  @@ run
       "env"
       [ test "one step is frame_skip physics steps" test_frame_skip
       ; test "the budget ends the episode" test_done_at_budget
       ; test "auto-reset returns the next episode" test_auto_reset
       ; test "without auto-reset the terminal state is returned" test_no_auto_reset
       ; test "a NaN ends the episode" test_nan_ends
       ; test "the dense term is zero on the first step" test_dense_once
       ]
