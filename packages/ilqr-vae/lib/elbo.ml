(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Ilqr_vae authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Base
open Nx
open Types

type ('w, 's) t =
  { elbo : ('w, 's) value
  ; log_likelihood : ('w, 's) value
  ; kl : ('w, 's) value
  }

let shape_string shape =
  String.concat ~sep:"; " (Array.to_list (Array.map shape ~f:Int.to_string))

let append_shape front tail = Array.concat [ front; tail ]

let check_shape ~what expected t =
  let got = Nx.shape t in
  if not (Array.equal Int.equal got expected)
  then
    invalid_arg
      (Printf.sprintf
         "Elbo.compute: %s must be [%s], got [%s]"
         what
         (shape_string expected)
         (shape_string got))

(* [time_major_axes ~time_axis rank] moves [time_axis] to the front, keeping
   every other axis in order. The likelihood and prior maps walk axis 0, so a
   batch-first tensor is transposed for the duration of the map. *)
let time_major_axes ~time_axis rank =
  time_axis
  :: List.filter (List.init rank ~f:Fn.id) ~f:(fun axis -> not (Int.equal axis time_axis))

let transpose_time ~time_axis t =
  let rank = Array.length (Nx.shape t) in
  transpose ~axes:(time_major_axes ~time_axis rank) t

(* [log_prior model params ~x0 ~u] is the log density of the model's prior
   over the latents at a sample: one value per member of the sample batch. The
   input prior is evaluated in parallel across steps, and only when the
   recognition infers the inputs at all: a recognition that leaves them at the
   point mass at zero has no input factor to weigh, and pricing the point mass
   would add a term the bound does not contain. *)
let log_prior
      (type w d l p e r)
      (model : (w, d, l, p, e, r, 's) Model.t)
      (params : (w, d, l, p, e, r, 's) Model.params)
      ~(x0 : (w, 's) value)
      ~(u : (w, 's) value)
  =
  let t_steps = Model.n_steps model in
  let u_rank = Array.length (Nx.shape u) in
  if u_rank < 3 || not (Int.equal (Array.length (Nx.shape x0)) (u_rank - 1))
  then
    invalid_arg
      (Printf.sprintf
         "Elbo.log_prior: expected u [batch…; n_steps; n_samples; m] and x0 [batch…; \
          n_samples; n], got [%s] and [%s]"
         (shape_string (Nx.shape u))
         (shape_string (Nx.shape x0)));
  let time_axis = u_rank - 3 in
  let sample_shape = Array.sub (Nx.shape x0) ~pos:0 ~len:(u_rank - 2) in
  let u_logp =
    if Recognition.infers_inputs (Model.recognition model)
    then (
      let u_by_time = transpose_time ~time_axis u in
      let ks = arange_at (beside u) (Model.dtype model) 0 t_steps 1 in
      let by_step =
        Rune.vmap
          Nx.Ptree.(pair tensor tensor @-> returns tensor)
          (fun (u_k, k) -> Prior.logp_t (Model.prior model) params.Model.prior ~k ~u:u_k)
          (u_by_time, ks)
      in
      sum ~axes:[ 0 ] by_step)
    else zeros_at (beside x0) (Model.dtype model) sample_shape
  in
  Infix.(u_logp + Initial.logp params.Model.initial_prior x0)

let compute
      (type w d l p e r)
      (model : (w, d, l, p, e, r, 's) Model.t)
      (params : (w, d, l, p, e, r, 's) Model.params)
      ?beta
      ~(posterior : (w, 's) Recognition.posterior)
      data
  =
  let beta =
    Option.value
      beta
      ~default:(scalar_at (beside posterior.Recognition.x0) (Model.dtype model) 1.0)
  in
  let t_steps = Model.n_steps model
  and n = Model.n model
  and m = Model.m model
  and n_output = Model.n_output model in
  let data_shape = Nx.shape data in
  let data_rank = Array.length data_shape in
  if
    data_rank < 2
    || (not (Int.equal data_shape.(data_rank - 2) t_steps))
    || not (Int.equal data_shape.(data_rank - 1) n_output)
  then
    invalid_arg
      (Printf.sprintf
         "Elbo.compute: data must be [n_steps; n_output] or [batch…; n_steps; n_output] \
          with n_steps = %d and n_output = %d, got [%s]"
         t_steps
         n_output
         (shape_string data_shape));
  let batch_dims = Array.sub data_shape ~pos:0 ~len:(data_rank - 2) in
  if Array.exists batch_dims ~f:(fun d -> d <= 0)
  then
    invalid_arg
      (Printf.sprintf
         "Elbo.compute: every batch axis of the data must be positive, got [%s]"
         (shape_string data_shape));
  let batch_rank = Array.length batch_dims in
  let log_prob_shape = Nx.shape posterior.Recognition.log_prob in
  if Array.length log_prob_shape <> batch_rank + 1
  then
    invalid_arg
      (Printf.sprintf
         "Elbo.compute: log_prob must be [batch…; n_samples] matching data [%s], got [%s]"
         (shape_string data_shape)
         (shape_string log_prob_shape));
  let n_samples = log_prob_shape.(batch_rank) in
  if n_samples <= 0 then invalid_arg "Elbo.compute: the posterior batch is empty";
  check_shape
    ~what:"log_prob"
    (append_shape batch_dims [| n_samples |])
    posterior.Recognition.log_prob;
  check_shape
    ~what:"x0"
    (append_shape batch_dims [| n_samples; n |])
    posterior.Recognition.x0;
  check_shape
    ~what:"u"
    (append_shape batch_dims [| t_steps; n_samples; m |])
    posterior.Recognition.u;
  let z =
    Dynamics.integrate_samples
      (Model.dynamics model)
      params.Model.dynamics
      ~x0:posterior.Recognition.x0
      ~u:posterior.Recognition.u
  in
  (* Observation [k] is emitted from the state reached by [k + 1] inputs.
     Observation potentials are computed once across [batch…; n_steps], moved to
     time-major order, and scored in parallel over the horizon and samples. *)
  let z_by_time = transpose_time ~time_axis:batch_rank z in
  let z_next = slice [ R (1, t_steps + 1) ] z_by_time in
  let (Likelihood.Prepared.T prep) = Likelihood.prepared (Model.likelihood model) in
  let sh, tp, tc = prep.prepare params.Model.likelihood data in
  let tp_by_time =
    Nx.Ptree.map prep.trial_param (fun _ t -> transpose_time ~time_axis:batch_rank t) tp
  in
  let tc_by_time =
    Nx.Ptree.map prep.trial_const (fun _ t -> transpose_time ~time_axis:batch_rank t) tc
  in
  let broadcast_samples ptree tree =
    Nx.Ptree.map ptree (fun _ t -> unsqueeze ~axes:[ batch_rank ] t) tree
  in
  let ks = arange_at (beside data) (Model.dtype model) 0 t_steps 1 in
  let step_ptree =
    Nx.Ptree.(pair tensor (pair prep.trial_param (pair prep.trial_const tensor)))
  in
  let likelihood_by_step =
    Rune.vmap
      Nx.Ptree.(step_ptree @-> returns tensor)
      (fun (z_k, (tp_k, (tc_k, k))) ->
         let tp_k = broadcast_samples prep.trial_param tp_k in
         let tc_k = broadcast_samples prep.trial_const tc_k in
         prep.logp_t sh tp_k tc_k ~k ~x:z_k)
      (z_next, (tp_by_time, (tc_by_time, ks)))
  in
  let log_likelihood_by_sample = sum ~axes:[ 0 ] likelihood_by_step in
  let log_prior_by_sample =
    log_prior model params ~x0:posterior.Recognition.x0 ~u:posterior.Recognition.u
  in
  (* The sampled KL, and the bound at [beta]. Both densities are evaluated at
     the same reparameterized draws; {!Recognition.infer} stopped the
     recognition's parameters inside [log_prob], so differentiating this is
     the path-derivative (sticking-the-landing) estimator of Roeder, Wu &
     Duvenaud (2017): the gradient reaches the recognition through the draws
     only. *)
  let kl_by_sample = Infix.(posterior.Recognition.log_prob - log_prior_by_sample) in
  let elbo_by_sample = Infix.(log_likelihood_by_sample - (kl_by_sample * beta)) in
  (* The bound is the mean over every draw of every trial. *)
  { elbo = mean elbo_by_sample
  ; log_likelihood = mean log_likelihood_by_sample
  ; kl = mean kl_by_sample
  }

let loss model params ?beta ?solve ~key ~n_samples data =
  let posterior = Model.infer model params ?solve ~n_samples ~key data in
  Infix.(-(compute model params ?beta ~posterior data).elbo)

let loss_fixed model params ?beta ~iters ~key ~n_samples data =
  loss model params ?beta ~solve:(Recognition.fixed ~iters ()) ~key ~n_samples data
