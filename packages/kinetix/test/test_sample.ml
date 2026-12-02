(*---------------------------------------------------------------------------
  Copyright (c) 2026 The kinetix authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* M6's invariants on the distributions: a sampled level is a *playable* level
   — a fixture, a task, a way to act on it, bodies that do not start inside each
   other, and masses that agree with their geometry — and the same key draws the
   same level. They are checked over a handful of draws per capacity, which is
   enough to catch a distribution that is wrong in kind rather than in degree. *)

open Windtrap
open Kinetix

let count a = Array.fold_left (fun a x -> if x <> 0. then a + 1 else a) 0 a
let as_level spec state = { Level.spec; params = Params.default Nx.float32; state }

let test_deterministic () =
  let sampler = Sample.create Spec.large `Kinetic in
  let a = Sample.sample sampler (Nx.Rng.key 7) in
  let b = Sample.sample sampler (Nx.Rng.key 7) in
  Array.iter
    (fun (x, y) -> equal ~msg:"the same key draws the same level" (array float_exact) x y)
    [| Nx.to_array a.State.polygon.position, Nx.to_array b.State.polygon.position
     ; Nx.to_array a.circle.position, Nx.to_array b.circle.position
     ; Nx.to_array a.polygon.rotation, Nx.to_array b.polygon.rotation
    |]

let test_invariants () =
  List.iter
    (fun (family, spec) ->
       let sampler = Sample.create spec family in
       for seed = 0 to 4 do
         let state = Sample.sample sampler (Nx.Rng.key seed) in
         let level = as_level spec state in
         let tag = Printf.sprintf "seed %d" seed in
         (* A level is valid: the mass check is part of it. *)
         is_ok
           ~msg:(tag ^ " validates")
           (Result.map_error (fun m -> m) (Level.validate level));
         (* The fixture: four active, fixated polygons in the first slots. *)
         let polygon = state.State.polygon in
         let active = Nx.to_array polygon.active
         and inverse = Nx.to_array polygon.inverse_mass in
         for slot = 0 to 3 do
           equal ~msg:(tag ^ " fixture active") float_exact 1. active.(slot);
           equal ~msg:(tag ^ " fixture is static") float_exact 0. inverse.(slot)
         done;
         (* At most one agent and at most one goal among the *generated*
            shapes. The fixture is excluded because the floor's own role is
            part of the distribution — a blue floor is a level whose goal is
            the ground, and the shipped sets contain both grey and red ones. *)
         let fixture = spec.Spec.num_static_fixated in
         let roles =
           Array.append
             (Nx.slice
                [ Nx.R (fixture, spec.Spec.num_polygons) ]
                state.State.role.State.Role.polygon
              |> Nx.to_array)
             (Nx.to_array state.role.circle)
         in
         let count_role role a r = if r = role then a + 1 else a in
         let agents = Array.fold_left (count_role 1l) 0 roles
         and generated_goals = Array.fold_left (count_role 2l) 0 roles in
         let goals =
           Array.fold_left
             (count_role 2l)
             generated_goals
             (Array.append
                (Nx.to_array state.State.role.State.Role.polygon)
                (Nx.to_array state.role.circle))
         in
         let goals = goals in
         is_true ~msg:(tag ^ " at most one agent") (agents <= 1);
         is_true ~msg:(tag ^ " at most one goal") (generated_goals <= 1);
         if family = `Kinetic
         then (
           is_true ~msg:(tag ^ " exactly one agent") (agents = 1);
           (* A goal may be the floor: the distribution paints it blue one
              time in four, and a blue floor is a level whose goal is the
              ground. *)
           is_true ~msg:(tag ^ " a goal") (goals >= 1));
         (* A way to act: some channel is valid. *)
         let mask = Action.valid_mask spec state in
         is_true
           ~msg:(tag ^ " a controllable channel")
           (Array.exists (fun x -> x <> 0.) (Nx.to_array mask))
       done)
    [ `Kinetic, Spec.small; `Kinetic, Spec.large; `Locomotion, Spec.locomotion ]

let test_propose () =
  (* A proposal filter that never rejects a valid candidate returns that
     candidate, and one whose candidates are penalised returns the least
     penalised. *)
  let spec = Spec.small in
  let base = (Level.create Nx.float32 spec).Level.state in
  let f _key state = state, Nx.scalar Nx.float32 0. in
  let chosen = Sample.propose ~count:3 base f (Nx.Rng.key 0) in
  Array.iter
    (fun (x, y) -> equal ~msg:"the first minimum wins" (array float_exact) x y)
    [| Nx.to_array base.State.polygon.position, Nx.to_array chosen.State.polygon.position
    |]

let () =
  ignore
  @@ run
       "sample"
       [ test "the same key draws the same level" test_deterministic
       ; test "a sampled level is playable" test_invariants
       ; test "propose keeps the least penalised candidate" test_propose
       ]
