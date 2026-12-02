(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx
open Windtrap
open Kinetix
open Kinetix_eval

let f64 = float64
let f32 = float32

let package_dir () =
  let rec up dir n =
    let candidates =
      [ Filename.concat dir "data/levels"
      ; Filename.concat dir "packages/kinetix/data/levels"
      ]
    in
    match List.find_opt Sys.file_exists candidates with
    | Some p -> Filename.dirname (Filename.dirname p)
    | None ->
      if n = 0
      then failf "no data/levels above %s" (Sys.getcwd ())
      else up (Filename.dirname dir) (n - 1)
  in
  up (Sys.getcwd ()) 10

let level_path suite name =
  Filename.concat
    (Filename.concat (Filename.concat (package_dir ()) "data/levels") suite)
    (name ^ ".json")

let all_finite ptree x =
  Ptree.fold ptree (fun _ leaf ok -> ok && item [] (all (isfinite leaf))) x true

let check_close ?(abs = 1e-6) ?(rel = 1e-6) ~msg want got =
  let tol = abs +. (rel *. Float.abs want) in
  equal ~msg (float tol) want got

let central_diff ?(h = 1e-7) f x = (f (x +. h) -. f (x -. h)) /. (2. *. h)

(* {1 Stage 1 gate: Step.step at rest on s/h2_one_wheel_car} *)

let test_step_at_rest () =
  let level = Level_io.read f64 (level_path "s" "h2_one_wheel_car") in
  let spec = level.Level.spec in
  let config = Step.config spec in
  let pairing = Pairing.create spec in
  let params = level.Level.params in
  let state0 = level.Level.state in
  let zero_ctrl = Action.create f64 spec in
  (* Loss reads both body containers and joint accumulators after all 10 solver
     sweeps on the level's exact resting state. *)
  let loss_of p s c =
    let next = Step.step config pairing p.Params.physics s c in
    let open Infix in
    sum next.State.circle.Body.position
    + sum next.State.polygon.Body.position
    + (sum next.State.circle.Body.velocity *$ 0.3)
    + (sum next.State.polygon.Body.velocity *$ 0.2)
  in
  let g_params =
    Rune.grad (Params.ptree ()) (fun p -> loss_of p state0 zero_ctrl) params
  in
  let g_state = Rune.grad (State.ptree ()) (fun s -> loss_of params s zero_ctrl) state0 in
  let drive_ctrl =
    Action.process
      `Continuous
      spec
      state0
      (create f64 [| Spec.num_actions spec |] [| 0.5; 0.; 0.; 0.; 0.; 0. |])
  in
  let g_ctrl =
    Rune.grad (Action.ptree ()) (fun c -> loss_of params state0 c) drive_ctrl
  in
  equal
    ~msg:"params grad finite at rest"
    bool
    true
    (all_finite (Params.ptree ()) g_params);
  equal ~msg:"state grad finite at rest" bool true (all_finite (State.ptree ()) g_state);
  equal ~msg:"control grad finite" bool true (all_finite (Action.ptree ()) g_ctrl);
  (* Central differences on physics scalars and on motor control at rest. *)
  let dt0 = item [] params.Params.physics.Params.Physics.dt in
  let fd_dt =
    central_diff
      (fun v ->
         let p =
           { params with
             Params.physics = { params.Params.physics with dt = scalar f64 v }
           }
         in
         item [] (loss_of p state0 zero_ctrl))
      dt0
  in
  check_close
    ~abs:1e-6
    ~rel:1e-6
    ~msg:"d(step)/d(dt) at rest"
    fd_dt
    (item [] g_params.Params.physics.Params.Physics.dt);
  let stiff0 = item [] params.Params.physics.Params.Physics.joint_stiffness in
  let fd_stiff =
    central_diff
      (fun v ->
         let p =
           { params with
             Params.physics =
               { params.Params.physics with joint_stiffness = scalar f64 v }
           }
         in
         item [] (loss_of p state0 drive_ctrl))
      stiff0
  in
  let g_params_drive =
    Rune.grad (Params.ptree ()) (fun p -> loss_of p state0 drive_ctrl) params
  in
  check_close
    ~abs:1e-6
    ~rel:1e-6
    ~msg:"d(step)/d(joint_stiffness)"
    fd_stiff
    (item [] g_params_drive.Params.physics.Params.Physics.joint_stiffness);
  let mu0 = item [] params.Params.physics.Params.Physics.base_friction in
  let fd_mu =
    central_diff
      (fun v ->
         let p =
           { params with
             Params.physics = { params.Params.physics with base_friction = scalar f64 v }
           }
         in
         item [] (loss_of p state0 drive_ctrl))
      mu0
  in
  check_close
    ~abs:1e-6
    ~rel:1e-6
    ~msg:"d(step)/d(base_friction)"
    fd_mu
    (item [] g_params_drive.Params.physics.Params.Physics.base_friction);
  let fd_motor0 =
    central_diff
      (fun v ->
         let act = create f64 [| Spec.num_actions spec |] [| v; 0.; 0.; 0.; 0.; 0. |] in
         let ctrl = Action.process `Continuous spec state0 act in
         item [] (loss_of params state0 ctrl))
      0.5
  in
  check_close
    ~abs:1e-6
    ~rel:1e-6
    ~msg:"d(step)/d(motor[0])"
    fd_motor0
    (item [ 0 ] g_ctrl.Action.motor)

(* {1 Stage 2 gate: Rollout vs Evaluate.episode across all 10 levels of s} *)

let s_levels_f64 () =
  let suite = Result.get_ok (Suite.of_name "s") in
  let levels32 = Result.get_ok (Suite.load suite) in
  let levels64 = Array.map (Level.cast f64) levels32 in
  suite, levels64

let test_rollout_agrees_with_evaluate () =
  let suite, levels = s_levels_f64 () in
  let spec = suite.Suite.spec in
  let params = Params.default f64 in
  let full_horizon = spec.Spec.max_timesteps in
  (* 1. Eager scripted solve on s/h2_one_wheel_car (solves at step ~38 < 60). *)
  let car = levels.(2) in
  let short_horizon = 60 in
  let forward_act = create f64 [| Spec.num_actions spec |] [| 1.; 0.; 0.; 0.; 0.; 0. |] in
  let env_car =
    Env.make
      ~auto_reset:false
      spec
      ~params
      ~action:`Multi_discrete
      ~observation:`Blind
      ~reset:(Env.Reset.of_level car)
      ()
  in
  let ep_car =
    Evaluate.episode env_car ~policy:(fun _ _ -> forward_act) (Rng.key 0) car.Level.state
  in
  let acts_car = stack ~axis:0 (List.init short_horizon (fun _ -> forward_act)) in
  let carry_car, out_car =
    Rollout.actions spec ~action:`Multi_discrete params car.Level.state acts_car
  in
  equal ~msg:"car solves early" bool true ep_car.Metrics.solved;
  check_close
    ~msg:"car returns"
    ep_car.Metrics.returns
    (item [] carry_car.Rollout.Carry.returns);
  check_close
    ~msg:"car length"
    ep_car.Metrics.length
    (item [] carry_car.Rollout.Carry.length);
  check_close
    ~msg:"car solved"
    (if ep_car.Metrics.solved then 1. else 0.)
    (item [] carry_car.Rollout.Carry.solved);
  check_close
    ~msg:"car goal_distance"
    ep_car.Metrics.goal_distance
    (item [] carry_car.Rollout.Carry.goal_distance);
  check_close
    ~msg:"sum of masked per-step rewards equals returns"
    ep_car.Metrics.returns
    (item [] (sum out_car.Rollout.Outcome.reward));
  check_close
    ~msg:"sum of alive flags equals episode length"
    ep_car.Metrics.length
    (item [] (sum out_car.Rollout.Outcome.alive));
  (* 2. Full 256-step random sequences across all 10 levels of s, with one
     compiled Env and compiled Rollout.{actions,scan}. *)
  let env =
    Env.make
      ~auto_reset:false
      spec
      ~params
      ~action:`Continuous
      ~observation:`Blind
      ~reset:(Env.Reset.of_level levels.(0))
      ()
  in
  let jit_actions =
    Rune.jit
      Ptree.(
        Params.ptree () @-> State.ptree () @-> tensor @-> returns (Rollout.Carry.ptree ()))
      (fun p s acts -> fst (Rollout.actions spec ~action:`Continuous p s acts))
  in
  let jit_scan =
    Rune.jit
      Ptree.(
        Params.ptree () @-> State.ptree () @-> tensor @-> returns (Rollout.Carry.ptree ()))
      (fun p s acts ->
         let (c, _), () =
           Rollout.scan
             spec
             ~action:`Continuous
             ~horizon:full_horizon
             ~carry:Ptree.tensor
             ~out:Ptree.unit
             ~policy:(fun _ step_t ->
               let act =
                 squeeze ~axes:[ 0 ] (take ~axis:0 (reshape [| 1 |] step_t) acts)
               in
               add_s step_t 1L, act)
             ~f:(fun _ _ -> ())
             p
             s
             (scalar_at (beside s.State.gravity) Nx.int64 0L)
         in
         c)
  in
  Array.iteri
    (fun idx lvl ->
       let root = Rng.fold_in (Rng.key 42) idx in
       let act_seq =
         Array.init full_horizon (fun t ->
           Action.sample `Continuous spec f64 (Rng.fold_in root t))
       in
       let step_ref = ref 0 in
       let ep =
         Evaluate.episode
           env
           ~policy:(fun _ _ ->
             let i = !step_ref in
             incr step_ref;
             act_seq.(i))
           root
           lvl.Level.state
       in
       let stacked_acts = stack ~axis:0 (Array.to_list act_seq) in
       let carry_act = jit_actions params lvl.Level.state stacked_acts in
       let carry_scan = jit_scan params lvl.Level.state stacked_acts in
       let tag what = Printf.sprintf "s[%d] %s" idx what in
       check_close
         ~msg:(tag "actions returns")
         ep.Metrics.returns
         (item [] carry_act.returns);
       check_close
         ~msg:(tag "scan returns")
         ep.Metrics.returns
         (item [] carry_scan.returns);
       check_close ~msg:(tag "length") ep.Metrics.length (item [] carry_act.length);
       check_close
         ~msg:(tag "solved")
         (if ep.Metrics.solved then 1. else 0.)
         (item [] carry_act.solved);
       check_close
         ~msg:(tag "goal_distance")
         ep.Metrics.goal_distance
         (item [] carry_act.goal_distance))
    levels;
  (* 3. Auto-reset mode (~reset) keeps alive = 1 and solves more than once. *)
  let acts_two_eps = stack ~axis:0 (List.init 90 (fun _ -> forward_act)) in
  let carry_reset, out_reset =
    Rollout.actions
      spec
      ~reset:car.Level.state
      ~action:`Multi_discrete
      params
      car.Level.state
      acts_two_eps
  in
  equal ~msg:"auto-reset stays alive" (float 1e-12) 1. (item [] carry_reset.alive);
  let episodes_ended = item [] (sum out_reset.done_) in
  equal ~msg:"auto-reset completes >= 2 episodes" bool true (episodes_ended >= 2.)

(* {1 Stage 6 acceptance: closed-form derivatives} *)

let test_closed_form_derivatives () =
  let spec = Spec.small in
  let l = Level.create f64 spec in
  (* Free-falling agent circle at (2.5, 3.5) above a fixated goal circle at
     (2.5, 1.0): over 5 env steps (10 substeps at dt = 1/60) the drop is
     9.81 * (1/3600) * 55 ≈ 0.150 m, so nothing touches. *)
  let l, _, _ = Level.add_circle l ~position:(2.5, 3.5) ~radius:0.2 ~role:1 () in
  let l, _, _ =
    Level.add_circle l ~position:(2.5, 1.0) ~radius:0.2 ~role:2 ~fixated:true ()
  in
  let state0 = l.Level.state in
  let params0 = Params.default f64 in
  let steps = 5 in
  let acts = zeros f64 [| steps; Spec.num_actions spec |] in
  let dt = item [] params0.Params.physics.Params.Physics.dt in
  let scale0 = item [] params0.Params.task.Params.Task.dense_reward_scale in
  let m1 = Float.of_int spec.Spec.frame_skip in
  let mT = Float.of_int (steps * spec.Spec.frame_skip) in
  (* y(m) = y0 + g_y * dt^2 * m(m+1)/2; distance(m) = y(m) - y_goal. *)
  let want_ddist_dgy = dt *. dt *. mT *. (mT +. 1.) /. 2. in
  let want_dret_dgy =
    scale0 *. dt *. dt *. ((m1 *. (m1 +. 1.)) -. (mT *. (mT +. 1.))) /. 2.
  in
  let g_state_dist =
    Rune.grad
      (State.ptree ())
      (fun s ->
         let carry, _ = Rollout.actions spec ~action:`Continuous params0 s acts in
         carry.Rollout.Carry.goal_distance)
      state0
  in
  let g_state_ret =
    Rune.grad
      (State.ptree ())
      (fun s ->
         let carry, _ = Rollout.actions spec ~action:`Continuous params0 s acts in
         carry.Rollout.Carry.returns)
      state0
  in
  check_close
    ~abs:1e-11
    ~rel:1e-11
    ~msg:"closed-form d(goal_distance)/d(gravity_y)"
    want_ddist_dgy
    (item [ 1 ] g_state_dist.State.gravity);
  check_close
    ~abs:1e-11
    ~rel:1e-11
    ~msg:"closed-form d(returns)/d(gravity_y)"
    want_dret_dgy
    (item [ 1 ] g_state_ret.State.gravity);
  (* d(returns)/d(dense_reward_scale) = d(m1) - d(mT), and agrees with central diff. *)
  let carry0, out0 = Rollout.actions spec ~action:`Continuous params0 state0 acts in
  ignore carry0;
  let d_first = item [ 0 ] out0.Rollout.Outcome.distance in
  let d_last = item [ steps - 1 ] out0.Rollout.Outcome.distance in
  let g_params_ret =
    Rune.grad
      (Params.ptree ())
      (fun p ->
         let carry, _ = Rollout.actions spec ~action:`Continuous p state0 acts in
         carry.Rollout.Carry.returns)
      params0
  in
  let got_dscale = item [] g_params_ret.Params.task.Params.Task.dense_reward_scale in
  check_close
    ~abs:1e-11
    ~rel:1e-11
    ~msg:"d(returns)/d(dense_reward_scale) = d_first - d_last"
    (d_first -. d_last)
    got_dscale

(* {1 Per-step differentiable loss signals} *)

let test_loss_signals () =
  let level = Level_io.read f64 (level_path "s" "h2_one_wheel_car") in
  let spec = level.Level.spec in
  let state = level.Level.state in
  let offset = Reward.goal_offset spec state in
  let dist = Reward.distance spec state in
  equal ~msg:"goal_offset shape" (array int) [| 2 |] (shape offset);
  check_close
    ~abs:1e-12
    ~rel:1e-12
    ~msg:"|goal_offset|^2 = distance^2 on one-agent-one-goal level"
    (Float.pow (item [] dist) 2.)
    (item [] (Vec2.squared_norm offset));
  (* Full 2-D Jacobian on agent circle (slot 1 in h2_one_wheel_car): moving
     agent by (dx, dy) shifts goal_offset by (dx, dy) even if coincident. *)
  let g_pos =
    Rune.grad
      (State.ptree ())
      (fun s ->
         let v = Reward.goal_offset spec s in
         Infix.((Vec2.x v *$ 2.) + (Vec2.y v *$ -3.)))
      state
  in
  check_close
    ~abs:1e-12
    ~msg:"d(offset)/d(agent.x)"
    2.
    (item [ 1; 0 ] g_pos.circle.position);
  check_close
    ~abs:1e-12
    ~msg:"d(offset)/d(agent.y)"
    (-3.)
    (item [ 1; 1 ] g_pos.circle.position);
  check_close
    ~abs:1e-12
    ~msg:"d(offset)/d(goal.x)"
    (-2.)
    (item [ 0; 0 ] g_pos.circle.position);
  check_close
    ~abs:1e-12
    ~msg:"d(offset)/d(goal.y)"
    3.
    (item [ 0; 1 ] g_pos.circle.position);
  (* Effort masks inactive thruster and passes active motor drive linearly. *)
  let act = create f64 [| Spec.num_actions spec |] [| 0.4; -0.2; 0.; 0.; 0.7; 0.3 |] in
  let ctrl = Action.process `Continuous spec state act in
  let eff = Action.effort state ctrl in
  equal
    ~msg:"effort shape is J + T"
    (array int)
    [| spec.Spec.num_joints + spec.Spec.num_thrusters |]
    (shape eff);
  check_close ~abs:1e-12 ~msg:"active motor effort" 0.4 (item [ 0 ] eff);
  check_close ~abs:1e-12 ~msg:"inactive thruster effort is 0" 0. (item [ 1 ] eff)

(* {1 Joint RNN + environment scan, corpus derivatives, remat, vmap and jit} *)

module Rnn = struct
  type ('a, _) params =
    { w_xh : 'a
    ; w_hh : 'a
    ; b_h : 'a
    ; w_hy : 'a
    ; b_y : 'a
    }
  [@@deriving ptree]

  module P = struct
    type ('a, 'd) t = ('a, 'd) params

    let walk = walk_params
  end

  let ptree () = Ptree.instantiate (module P)

  let init ~key dt ~obs_dim ~hid_dim ~act_dim =
    let open Infix in
    let keys = Rng.split ~n:4 key in
    let scale n = Float.sqrt (1. /. Float.of_int n) in
    { w_xh = Rng.normal ~key:keys.(0) dt [| obs_dim; hid_dim |] *$ scale obs_dim
    ; w_hh = Rng.normal ~key:keys.(1) dt [| hid_dim; hid_dim |] *$ (0.5 *. scale hid_dim)
    ; b_h = zeros dt [| hid_dim |]
    ; w_hy = Rng.normal ~key:keys.(2) dt [| hid_dim; act_dim |] *$ (0.3 *. scale hid_dim)
    ; b_y = full dt [| act_dim |] 0.25
    }

  let step theta h obs =
    let open Infix in
    let h_next = tanh ((obs *@ theta.w_xh) + (h *@ theta.w_hh) + theta.b_h) in
    (* Keep drives smoothly inside (-0.75, 0.75) / (0.05, 0.95) so continuous
       clamps do not saturate on step 0. *)
    let raw = tanh ((h_next *@ theta.w_hy) + theta.b_y) in
    let act = (raw *$ 0.45) +$ 0.3 in
    h_next, act
end

let obs_dim_flat spec =
  match Observation.shape `Symbolic_flat spec with
  | Observation.Tensor [| d |] -> d
  | _ -> failwith "unexpected symbolic_flat shape"

let joint_loss ?config ?(remat = false) spec ~horizon theta params state0 h0 =
  let (_final_carry, _h_last), step_losses =
    Rollout.scan
      ?config
      ~remat
      spec
      ~action:`Continuous
      ~horizon
      ~carry:Ptree.tensor
      ~out:Ptree.tensor
      ~policy:(fun state h -> Rnn.step theta h (Observation.flat spec state))
      ~f:(fun out act ->
        let open Infix in
        let goal = Vec2.squared_norm out.Rollout.Outcome.goal_offset in
        let ctrl = sum (square (Action.channels `Continuous spec act)) in
        out.alive * (goal + (ctrl *$ 1e-2)))
      params
      state0
      h0
  in
  sum step_losses

let test_joint_rnn_corpus_and_remat () =
  let suite, levels = s_levels_f64 () in
  let spec = suite.Suite.spec in
  let config = Step.config ~iterations:4 spec in
  let obs_dim = obs_dim_flat spec in
  let hid_dim = 8 in
  let act_dim = Spec.num_actions spec in
  let horizon = 6 in
  let params = Params.default f64 in
  let theta = Rnn.init ~key:(Rng.key 11) f64 ~obs_dim ~hid_dim ~act_dim in
  let dir = Rnn.init ~key:(Rng.key 29) f64 ~obs_dim ~hid_dim ~act_dim in
  let h0 = zeros f64 [| hid_dim |] in
  let smooth_count = ref 0 in
  Array.iteri
    (fun idx lvl ->
       let state0 = lvl.Level.state in
       let f th = joint_loss ~config spec ~horizon th params state0 h0 in
       let loss, grad = Rune.value_and_grad (Rnn.ptree ()) f theta in
       let loss_jvp, dloss = Rune.jvp (Rnn.ptree ()) Ptree.tensor f theta dir in
       equal
         ~msg:(Printf.sprintf "s[%d] loss finite" idx)
         bool
         true
         (Float.is_finite (item [] loss));
       equal
         ~msg:(Printf.sprintf "s[%d] grad finite" idx)
         bool
         true
         (all_finite (Rnn.ptree ()) grad);
       check_close
         ~abs:1e-12
         ~rel:1e-12
         ~msg:(Printf.sprintf "s[%d] primal loss = jvp primal" idx)
         (item [] loss)
         (item [] loss_jvp);
       let grad_dot_dir = item [] (Ptree.dot (Rnn.ptree ()) f64 grad dir) in
       check_close
         ~abs:1e-10
         ~rel:1e-10
         ~msg:(Printf.sprintf "s[%d] grad · dir = jvp" idx)
         (item [] dloss)
         grad_dot_dir;
       (* Detect whether a contact switches between +h and -h along dir. *)
       let h = 1e-6 in
       let shift s = Ptree.axpy (Rnn.ptree ()) (scalar f64 s) dir theta in
       let contacts_along th =
         let (final_c, _), () =
           Rollout.scan
             ~config
             spec
             ~action:`Continuous
             ~horizon
             ~carry:Ptree.tensor
             ~out:Ptree.unit
             ~policy:(fun st hc -> Rnn.step th hc (Observation.flat spec st))
             ~f:(fun _ _ -> ())
             params
             state0
             h0
         in
         let c = final_c.Rollout.Carry.state.State.contact in
         Array.concat
           [ to_array c.Contact.polygon_polygon.active
           ; to_array c.Contact.circle_polygon.active
           ; to_array c.Contact.circle_circle.active
           ]
       in
       let c_plus = contacts_along (shift h)
       and c_minus = contacts_along (shift (-.h)) in
       let same_contacts = Array.equal Float.equal c_plus c_minus in
       let fd = (item [] (f (shift h)) -. item [] (f (shift (-.h)))) /. (2. *. h) in
       if same_contacts
       then (
         incr smooth_count;
         check_close
           ~abs:5e-5
           ~rel:5e-5
           ~msg:(Printf.sprintf "s[%d] smooth central diff" idx)
           fd
           (item [] dloss)))
    levels;
  equal ~msg:"most s levels are smooth at h=1e-6" bool true (!smooth_count >= 7);
  (* Rematerialised scan agrees with plain scan on primal and gradient. *)
  let car_state = levels.(2).Level.state in
  let l_plain, g_plain =
    Rune.value_and_grad
      (Rnn.ptree ())
      (fun th -> joint_loss ~config ~remat:false spec ~horizon th params car_state h0)
      theta
  in
  let l_remat, g_remat =
    Rune.value_and_grad
      (Rnn.ptree ())
      (fun th -> joint_loss ~config ~remat:true spec ~horizon th params car_state h0)
      theta
  in
  check_close
    ~abs:1e-12
    ~rel:1e-12
    ~msg:"remat primal"
    (item [] l_plain)
    (item [] l_remat);
  let diff_norm =
    let delta = Ptree.axpy (Rnn.ptree ()) (scalar f64 (-1.)) g_plain g_remat in
    item [] (Ptree.norm (Rnn.ptree ()) f64 delta)
  in
  equal ~msg:"remat gradient agrees to 1e-11" (float 1e-11) 0. diff_norm

let cast_same (type v s a b d) (dt : (v, s) dtype) (t : (a, b, d) t) : (v, s, d) t =
  match Dtype.equal_witness (dtype t) dt with
  | Some Type.Equal -> t
  | None -> failwith "mismatched ptree leaf dtype"

let pack_column (type v s d) (dt : (v, s) dtype) (column : d packed list) : d packed =
  let arrs = List.map (fun (P t) -> cast_same dt t) column in
  P (stack ~axis:0 arrs)

let stack_trees ptree xs =
  let head = List.hd xs in
  let rows = List.map (fun x -> fst (Ptree.flatten ptree x)) xs in
  let n_leaves = List.length (List.hd rows) in
  let stacked =
    List.init n_leaves (fun k ->
      let column = List.map (fun ls -> List.nth ls k) rows in
      match List.hd column with
      | P first -> pack_column (dtype first) column)
  in
  Ptree.rebuild ptree ~like:head stacked

let test_jit_and_vmap () =
  let suite = Result.get_ok (Suite.of_name "s") in
  let levels = Result.get_ok (Suite.load suite) in
  let spec = suite.Suite.spec in
  let config = Step.config ~iterations:2 spec in
  let obs_dim = obs_dim_flat spec in
  let hid_dim = 8 in
  let act_dim = Spec.num_actions spec in
  let horizon = 3 in
  let params = Params.default f32 in
  let theta = Rnn.init ~key:(Rng.key 5) f32 ~obs_dim ~hid_dim ~act_dim in
  let dir = Rnn.init ~key:(Rng.key 9) f32 ~obs_dim ~hid_dim ~act_dim in
  let h0 = zeros f32 [| hid_dim |] in
  (* Batched vmap over 4 distinct levels, both inside value_and_grad and
     inside jvp (the forward-mode sketch composition SOFO uses), compiled with jit. *)
  let batch = 4 in
  let chosen_states = List.init batch (fun i -> levels.(i).Level.state) in
  let batched_states = stack_trees (State.ptree ()) chosen_states in
  let batched_h0 = stack ~axis:0 (List.init batch (fun _ -> h0)) in
  let batched_params =
    Ptree.map
      (Params.ptree ())
      (fun _ x -> stack ~axis:0 (List.init batch (fun _ -> x)))
      params
  in
  let per_world_loss th (p, s, h) = joint_loss ~config spec ~horizon th p s h in
  let vmapped_losses th p s h =
    Rune.vmap
      Ptree.(triple (Params.ptree ()) (State.ptree ()) tensor @-> returns tensor)
      (per_world_loss th)
      (p, s, h)
  in
  let compiled_batched_vag =
    Rune.jit
      Ptree.(
        Rnn.ptree ()
        @-> Params.ptree ()
        @-> State.ptree ()
        @-> tensor
        @-> returns (pair tensor (Rnn.ptree ())))
      (fun th p s h ->
         Rune.value_and_grad
           (Rnn.ptree ())
           (fun th' -> mean (vmapped_losses th' p s h))
           th)
  in
  let b_loss, b_grad =
    compiled_batched_vag theta batched_params batched_states batched_h0
  in
  (* Compare against the mean of 4 separate eager runs. *)
  let indiv =
    List.map
      (fun s ->
         Rune.value_and_grad
           (Rnn.ptree ())
           (fun th -> joint_loss ~config spec ~horizon th params s h0)
           theta)
      chosen_states
  in
  let want_mean_loss =
    List.fold_left (fun acc (l, _) -> acc +. item [] l) 0. indiv /. Float.of_int batch
  in
  check_close
    ~abs:1e-5
    ~rel:1e-5
    ~msg:"batched jit vmap loss"
    want_mean_loss
    (item [] b_loss);
  let sum_grad =
    List.fold_left
      (fun acc (_, g) -> Ptree.axpy (Rnn.ptree ()) (scalar f32 1.) g acc)
      (Ptree.scale (Rnn.ptree ()) (scalar f32 0.) theta)
      indiv
  in
  let want_mean_grad =
    Ptree.scale (Rnn.ptree ()) (scalar f32 (1. /. Float.of_int batch)) sum_grad
  in
  let b_grad_err =
    let delta = Ptree.axpy (Rnn.ptree ()) (scalar f32 (-1.)) want_mean_grad b_grad in
    item [] (Ptree.norm (Rnn.ptree ()) f32 delta)
  in
  equal ~msg:"batched jit vmap grad" (float 1e-4) 0. b_grad_err;
  (* Compiled batched forward-mode JVP over k=3 tangent directions (Sofo.sketch's shape). *)
  let dir_list =
    [ dir
    ; Rnn.init ~key:(Rng.key 13) f32 ~obs_dim ~hid_dim ~act_dim
    ; Rnn.init ~key:(Rng.key 17) f32 ~obs_dim ~hid_dim ~act_dim
    ]
  in
  let batched_dirs = stack_trees (Rnn.ptree ()) dir_list in
  let compiled_sketch_jvp =
    Rune.jit
      Ptree.(
        Rnn.ptree ()
        @-> Rnn.ptree ()
        @-> Params.ptree ()
        @-> State.ptree ()
        @-> tensor
        @-> returns tensor)
      (fun th ds p s h ->
         Rune.vmap
           Ptree.(Rnn.ptree () @-> returns tensor)
           (fun d ->
              snd
                (Rune.jvp
                   (Rnn.ptree ())
                   Ptree.tensor
                   (fun th' -> mean (vmapped_losses th' p s h))
                   th
                   d))
           ds)
  in
  let got_jvps =
    compiled_sketch_jvp theta batched_dirs batched_params batched_states batched_h0
  in
  List.iteri
    (fun k d ->
       let want = item [] (Ptree.dot (Rnn.ptree ()) f32 want_mean_grad d) in
       check_close
         ~abs:1e-4
         ~rel:1e-4
         ~msg:(Printf.sprintf "jitted vmap(jvp) tangent %d" k)
         want
         (item [ k ] got_jvps))
    dir_list

let test_pixel_and_observation_ptree () =
  let spec = { Spec.small with Spec.downscale = 10 } in
  let l = Level.create f64 spec in
  (* Place a circle at (1.0, 1.0), which at ppu = 100/10 = 10 lands on exact
     pixel (10, 10) where dx = 0 and dy = 0 in disc_coverage. *)
  let l, _, _ = Level.add_circle l ~position:(1.0, 1.0) ~radius:0.3 ~role:1 () in
  let state = l.Level.state in
  let g_state = Rune.grad (State.ptree ()) (fun s -> sum (Pixel.render spec s)) state in
  equal
    ~msg:"Pixel.render grad finite on exact pixel centre"
    bool
    true
    (all_finite (State.ptree ()) g_state);
  (* Regression: an agent circle touching the floor (role 0) must not trigger
     a distant polygon goal (role 2) via [ncr] × [ncr; 1] broadcasting. *)
  let l_bug = Level.create f64 Spec.small in
  let l_bug, _, _ =
    Level.add_circle l_bug ~position:(1.0, 0.35) ~radius:0.25 ~role:1 ()
  in
  let l_bug, _, _ =
    Level.add_rectangle
      l_bug
      ~position:(4.0, 4.0)
      ~dimensions:(0.4, 0.4)
      ~role:2
      ~fixated:true
      ()
  in
  let stepped_bug = Collision.manifolds (Pairing.create Spec.small) l_bug.Level.state in
  equal
    ~msg:"circle touching floor does not solve distant polygon goal"
    (float 1e-12)
    0.
    (item [] (Reward.sparse Spec.small stepped_bug));
  equal
    ~msg:"circle touching floor has solved = 0"
    (float 1e-12)
    0.
    (item [] (Reward.info Spec.small stepped_bug).Reward.solved);
  List.iter
    (fun kind ->
       let obs = Observation.get kind spec state in
       let leaves, _ = Ptree.flatten (Observation.ptree ()) obs in
       let rebuilt = Ptree.rebuild (Observation.ptree ()) ~like:obs leaves in
       equal
         ~msg:"Observation.ptree round-trip leaf count"
         int
         (List.length leaves)
         (List.length (fst (Ptree.flatten (Observation.ptree ()) rebuilt))))
    [ `Symbolic_flat; `Symbolic_flat_padded; `Symbolic_entity; `Pixels; `Blind ]

let () =
  ignore
  @@ run
       "rollout"
       [ test "Step.step differentiates at rest on s/h2_one_wheel_car" test_step_at_rest
       ; test
           "Rollout agrees with Evaluate.episode across all 10 levels of s"
           test_rollout_agrees_with_evaluate
       ; test
           "closed-form gravity and dense_reward_scale derivatives"
           test_closed_form_derivatives
       ; test "per-step goal_offset and effort loss signals" test_loss_signals
       ; test
           "joint RNN + env scan: corpus finite diffs, transpose and remat"
           test_joint_rnn_corpus_and_remat
       ; test "jit and vmap over value_and_grad and forward-mode jvp" test_jit_and_vmap
       ; test
           "Pixel.render at grid centre and Observation.ptree"
           test_pixel_and_observation_ptree
       ]
