"""The actual algorithm: rollout, residual training, ATS update, policy BPTT.

JAX-heavy code paths. Keeps the linearization-free helpers (``_rollout_tracking_rmse``,
``compute_eval_metrics``, ``build_collection_row``) in the same module since
they're consumed only by the same per-version inner loop.
"""
from __future__ import annotations

import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
from jax.scipy.spatial.transform import Rotation

from lafr.algos.bptt import train_bptt
from lafr.algos.vjp import ATSTimeScaleConfig, make_ats_step
from lafr.envs.state_traj_tracking_env import StateTrajTrackingEnv
from lafr.envs.wrappers import LogEnvState, MinMaxObservationWrapper, VecEnv
from lafr.modules import MLP
from lafr.modules.acc_residual_module import AccResidualModuleMLP
from lafr.modules.residual_module import ParallelResidualModuleMLP
from lafr.objects import TrajColumns
from lafr.objects.point_mass import PointMassState
from lafr.online_learning.cli import PipelineConfig
from lafr.online_learning.env_setup import make_ref_args, remap_state_reference_phase
from lafr.online_learning.io import block_until_ready_tree, tree_to_float32
from lafr.online_learning.sitl_flight import heading_command, wrap, yaw_target_dir
from lafr.utils.pytrees import pytree_get_item
from lafr.utils.random import random_rotation


def _level_keys(qs0, qs1) -> dict[str, Any]:
    """Rollout keys beyond p, v: R, omega for the quadrotor; a, psi for the acc-level point mass."""
    if isinstance(qs0, PointMassState):
        keys = {"a0": qs0.a, "a1": qs1.a, "psi0": qs0.psi, "psi1": qs1.psi}
        if qs0.psi_cmd_queue.shape[-1] > 0:  # yaw dead time: the oldest queued setpoint acts this step
            keys["psi_act0"] = qs0.psi_cmd_queue[..., 0]
        return keys
    return {"R0": qs0.R, "R1": qs1.R, "omega1": qs1.omega}


def rollout_real_world(
    raw_env: StateTrajTrackingEnv,
    model: MLP,
    params: Any,
    *,
    num_envs: int,
    num_steps: int,
    key: jax.Array,
    wind: tuple[float, float, float],
    time_scale: float,
    initial_state: Any | None = None,
    previous_time_scale: float | None = None,
) -> dict[str, np.ndarray]:
    norm_env = MinMaxObservationWrapper(raw_env)
    wrapped = VecEnv(norm_env)
    vstep = jax.vmap(norm_env._step, in_axes=(0, 0, None, 0, None))
    action_low = raw_env.action_space.low
    action_high = raw_env.action_space.high
    wind_acc = jnp.asarray(wind, dtype=jnp.float32)
    dt = jnp.asarray(raw_env.dt, dtype=jnp.float32)
    ref_args = make_ref_args(raw_env, time_scale)

    key, key_reset = jax.random.split(key)
    reset_keys = jax.random.split(key_reset, num_envs)
    if initial_state is None:
        state, obs = wrapped.reset(reset_keys, None, ref_args)
    else:
        initial_state = remap_state_reference_phase(
            raw_env,
            initial_state,
            previous_time_scale=previous_time_scale,
            next_time_scale=time_scale,
        )
        state, obs = wrapped.reset(reset_keys, initial_state, ref_args)
    initial_state = state
    init_ref_idx = state.init_ref_traj_idx

    def step_fn(carry, step_key):
        state, obs = carry
        action = jnp.clip(model.apply(params, obs), action_low, action_high)
        next_last_actions = jnp.roll(state.last_actions, shift=-1, axis=1)
        next_last_actions = next_last_actions.at[:, -1, :].set(action)
        applied_action = next_last_actions[:, 0, :]

        keys = jax.random.split(step_key, num_envs)
        trans = vstep(state, action, {}, keys, ref_args)
        next_state = trans.state

        qs = next_state.quadrotor_state
        qs = qs.replace(
            p=qs.p + qs.v * 0.0 + 0.5 * wind_acc * dt * dt,
            v=qs.v + wind_acc * dt,
        )
        next_state = next_state.replace(quadrotor_state=qs)

        # Recompute normalized obs after applying the external disturbance.
        next_state, next_obs = wrapped.reset(keys, next_state, ref_args)

        sample = {
            "p0": state.quadrotor_state.p,
            "v0": state.quadrotor_state.v,
            "time0": state.time,
            "init_ref_idx0": state.init_ref_traj_idx,
            "last_actions0": state.last_actions,
            "state_pre": state,            # full EnvState pytree (for CL-sens ATS)
            "time1": next_state.time,
            "applied_action": applied_action,
            "p1": next_state.quadrotor_state.p,
            "v1": next_state.quadrotor_state.v,
            "command_action": action,
            "reward": trans.reward,
            **_level_keys(state.quadrotor_state, next_state.quadrotor_state),
        }
        return (next_state, next_obs), sample

    keys = jax.random.split(key, num_steps)
    (final_state, final_obs), samples = jax.lax.scan(step_fn, (state, obs), keys)
    jax.block_until_ready(samples["p1"])
    state_pre_seq = samples.pop("state_pre")  # keep as device pytree for ATS CL-sens
    return {name: np.asarray(value) for name, value in samples.items()} | {
        "init_ref_idx": np.asarray(init_ref_idx),
        "ref_traj": np.asarray(ref_args[0]),
        "time_scale": np.asarray(time_scale, dtype=np.float32),
        "initial_state": initial_state,
        "final_state": final_state,
        "final_obs": final_obs,
        "state_pre_seq": state_pre_seq,
    }


def make_residual_dataset(
    rollout: dict[str, np.ndarray],
    *,
    mass: float,
    dt: float,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build the AD-through-integrator training dataset (N, 31); `mask` keeps only flagged steps.

    A rollout with a measured ``dt_seq`` (SITL) adds a 32nd column: each transition's dt [s].
    An acc-level rollout (psi0 key) gives the (N, 18 | 19) AccResidualModuleMLP layout instead.

    Columns: ``p(3) | vec(R)(9) | v(3) | c(1) | omega(3) | v1(3) | R1_flat(9)``
    Inputs are paper-faithful zeta = [p, vec(R), v, c, omega]; targets are the
    measured next-state ``(v_{k+1}, R_{k+1})`` so the AD-through-integrator loss
    (paper Eq. 5) can compare the Lie-group integrator's output against ground
    truth.
    """
    col = lambda key, n: np.asarray(rollout[key], dtype=np.float64).reshape(-1, n)
    if "psi0" in rollout:
        u, psi0 = col("applied_action", 5), col("psi0", 1)
        # The yaw setpoint acting over the step: the one sent yaw_delay earlier if the model has a dead time.
        psi_cmd = col("psi_act0", 1)[:, 0] if "psi_act0" in rollout else heading_command(psi0[:, 0], u[:, 3:5].T)
        dataset = np.column_stack([col("p0", 3), col("v0", 3), col("a0", 3), psi0, u[:, :3], psi_cmd,
                                   col("v1", 3), col("psi1", 1)]).astype(np.float32)
    else:
        applied = col("applied_action", 4)
        dataset = np.column_stack([col("p0", 3), col("R0", 9), col("v0", 3), applied[:, :1] / float(mass),
                                   applied[:, 1:4], col("v1", 3), col("R1", 9)]).astype(np.float32)
    if "dt_seq" in rollout:
        dataset = np.column_stack([dataset, np.asarray(rollout["dt_seq"]).reshape(-1)]).astype(np.float32)
    if mask is not None:
        dataset = dataset[np.asarray(mask, dtype=bool).reshape(-1)]
    if len(dataset) == 0:
        raise ValueError(f"Residual dataset is empty, shape {dataset.shape}")
    if not np.isfinite(dataset).all():
        raise ValueError("Residual dataset contains NaN or Inf values")
    return dataset


def train_residual_model(
    dataset: np.ndarray,
    *,
    num_models: int,
    epochs: int,
    batch_size: int,
    dt: float = 0.02,
    spectral_lambda: float = 1.0e-4,
    lag_rates: tuple | None = None,
) -> tuple[dict[str, Any], float]:
    """lag_rates (k_a, k_psi) selects the acc-level residual (AccResidualModuleMLP)."""
    hyperparams = {
        "learning_rate": 1e-3,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "eval_every": max(1, min(10, int(epochs))),
        "early_stop": False,
        "dt": float(dt),
        "spectral_lambda": float(spectral_lambda),
    }
    module = (ParallelResidualModuleMLP(hyperparams=hyperparams, num_models=int(num_models)) if lag_rates is None
              else AccResidualModuleMLP(hyperparams=hyperparams, num_models=int(num_models), lag_rates=lag_rates))
    module.set_dataset(dataset=dataset, quiet=True)
    start = time.perf_counter()
    module.train(quiet=True)
    residual_params = tree_to_float32({"model_params": module.model_params, "norm_stats": module.norm_stats})
    block_until_ready_tree(residual_params)
    seconds = time.perf_counter() - start
    return residual_params, seconds


def train_policy_once(
    raw_env: StateTrajTrackingEnv,
    train_env: VecEnv,
    train_state: TrainState,
    residual_params: dict[str, Any],
    *,
    num_envs: int,
    num_epochs: int,
    key: jax.Array,
    time_scale: float,
    rollout: dict[str, Any] | None = None,
    cfg: PipelineConfig | None = None,
) -> tuple[TrainState, jax.Array, np.ndarray, np.ndarray, float, float]:
    key_reset, key_train = jax.random.split(key)
    ref_args = make_ref_args(raw_env, time_scale)
    env_state, obs, _ = _reset_train_env(
        train_env, raw_env,
        num_envs=num_envs, key=key_reset, ref_args=ref_args,
        rollout=rollout, cfg=cfg,
    )
    start = time.perf_counter()
    result = train_bptt(
        env=train_env,
        env_state=env_state,
        obs=obs,
        train_state=train_state,
        num_epochs=int(num_epochs),
        num_steps_per_epoch=raw_env.max_steps_in_episode,
        num_envs=int(num_envs),
        res_model_params=residual_params,
        key=key_train,
        fixed_ref_traj=ref_args[0],
        init_time_scale=time_scale,
    )
    block_until_ready_tree(
        {
            "metrics": result["metrics"],
            "time_scales": result["time_scales"],
            "train_state": result["runner_state"].train_state,
            "final_time_scale": result["final_time_scale"],
        }
    )
    seconds = time.perf_counter() - start
    next_state = result["runner_state"].train_state
    final_time_scale = float(np.asarray(result["final_time_scale"]))
    return (
        next_state,
        result["runner_state"].key,
        np.asarray(result["metrics"]),
        np.asarray(result["time_scales"]),
        final_time_scale,
        seconds,
    )


def _sample_anchored_train_state(
    rollout: dict[str, Any],
    raw_env: StateTrajTrackingEnv,
    *,
    num_envs: int,
    key: jax.Array,
    cfg: PipelineConfig,
) -> LogEnvState:
    """RASH-BPTT real-world anchoring (paper Sec. 4.3).

    Draw num_envs BPTT initial states from the collected real rollout, with a
    small DR perturbation around each anchored state. The returned LogEnvState
    is vmap-ready (every leaf has leading dim num_envs). dr_force is reset to
    0: the policy learns to recover from the rollout's residual gap, not from
    synthetic forcing carried over from the real-world disturbance.
    """
    anchored = pytree_get_item(rollout["state_pre_seq"], (slice(None), 0))
    H = anchored.time.shape[0]

    key_idx, key_p, key_R, key_v, key_omega = jax.random.split(key, 5)
    batched = pytree_get_item(anchored, jax.random.randint(key_idx, (num_envs,), 0, H))

    pos_std = cfg.policy_anchor_position_std
    vel_std = cfg.policy_anchor_velocity_std
    omega_std = cfg.policy_anchor_omega_std
    yaw_scale = cfg.policy_anchor_yaw_scale
    pr_scale = cfg.policy_anchor_pitch_roll_scale
    omega_min = raw_env.omega_min
    omega_max = raw_env.omega_max

    def perturb_qs(qs, k_p, k_R, k_v, k_omega):
        p_new = qs.p + jax.random.normal(k_p, (3,)) * pos_std
        if isinstance(qs, PointMassState):  # acc level: heading noise as random_rotation's yaw; a kept
            psi = qs.psi + yaw_scale * jax.random.uniform(k_R, minval=-jnp.pi, maxval=jnp.pi)
            return qs.replace(p=p_new, v=qs.v + jax.random.normal(k_v, (3,)) * vel_std, psi=wrap(psi, jnp))
        rot_noise = random_rotation(k_R, yaw_scale, pr_scale, pr_scale)
        R_new = (Rotation.from_matrix(qs.R) * rot_noise).as_matrix()
        v_new = qs.v + jax.random.normal(k_v, (3,)) * vel_std
        omega_new = jnp.clip(
            qs.omega + jax.random.normal(k_omega, (3,)) * omega_std,
            omega_min, omega_max,
        )
        return qs.replace(p=p_new, R=R_new, v=v_new, omega=omega_new)

    perturbed_qs = jax.vmap(perturb_qs)(
        batched.quadrotor_state,
        jax.random.split(key_p, num_envs),
        jax.random.split(key_R, num_envs),
        jax.random.split(key_v, num_envs),
        jax.random.split(key_omega, num_envs),
    )
    inner = batched.replace(
        quadrotor_state=perturbed_qs,
        dr_force=jnp.zeros((num_envs, 3), dtype=jnp.float32),
    )

    return LogEnvState(
        env_state=inner,
        episode_returns=jnp.zeros(num_envs, dtype=jnp.float32),
        episode_lengths=jnp.zeros(num_envs, dtype=jnp.int32),
        returned_episode_returns=jnp.zeros(num_envs, dtype=jnp.float32),
        returned_episode_lengths=jnp.zeros(num_envs, dtype=jnp.int32),
        timestep=jnp.zeros(num_envs, dtype=jnp.int32),
    )


def _reset_train_env(
    train_env: VecEnv,
    raw_env: StateTrajTrackingEnv,
    *,
    num_envs: int,
    key: jax.Array,
    ref_args: tuple,
    rollout: dict[str, Any] | None,
    cfg: PipelineConfig | None,
) -> tuple[Any, jax.Array, jax.Array]:
    """Reset for BPTT training. Anchors initial states to the just-collected
    real rollout when ``cfg.policy_anchor_real`` is on; otherwise full reset
    around the reference trajectory. Returns ``(env_state, obs, key)``.
    """
    key, key_reset = jax.random.split(key)
    reset_keys = jax.random.split(key_reset, num_envs)
    if cfg is not None and cfg.policy_anchor_real and rollout is not None:
        key, key_anchor = jax.random.split(key)
        anchored = _sample_anchored_train_state(
            rollout, raw_env, num_envs=num_envs, key=key_anchor, cfg=cfg,
        )
        env_state, obs = train_env.reset(reset_keys, anchored, ref_args)
    else:
        env_state, obs = train_env.reset(reset_keys, None, ref_args)
    return env_state, obs, key


def flatten_rollout_to_buffer(
    rollout: dict[str, Any],
    raw_env: StateTrajTrackingEnv,
    *,
    horizon: int,
) -> dict[str, Any]:
    """Materialize the closed-loop sensitivity ATS buffer from a real rollout.

    The rollout dict (produced by ``rollout_real_world``) carries scan-stacked
    samples shaped ``[H, num_envs, ...]``; we squeeze ``num_envs == 1`` (single-env
    real-world collection) and slice the first ``horizon`` steps.
    """
    state_pre_seq = rollout["state_pre_seq"]
    action_seq = jnp.asarray(rollout["applied_action"])  # [H, 1, 4]
    init_ref_idx = jnp.asarray(rollout["init_ref_idx"])

    # Squeeze the trailing num_envs == 1 dimension.
    state_seq = jax.tree_util.tree_map(lambda v: v[:horizon, 0], state_pre_seq)
    action_seq = action_seq[:horizon, 0]

    # Absolute time per step: \bar t_k = state_pre.init_ref_traj_idx * dt + state_pre.time.
    dt = float(raw_env.dt)
    time_abs_seq = state_seq.init_ref_traj_idx * dt + state_seq.time
    return {
        "state_seq": state_seq,
        "action_seq": action_seq,
        "time_abs_seq": time_abs_seq,
        "init_ref_idx": init_ref_idx,
    }


def build_ats_step(
    raw_env: StateTrajTrackingEnv,
    model: MLP,
    cfg: PipelineConfig,
) -> Callable:
    ref_poly_base = getattr(raw_env, "ref_poly", None)
    if ref_poly_base is None:
        raise ValueError("ATS requires a polynomial reference trajectory")
    ats_cfg = ATSTimeScaleConfig(
        min_time_scale=cfg.min_time_scale,
        max_time_scale=float(raw_env.init_time_scale),
        lr=cfg.time_scale_lr,
        grad_clip=cfg.time_scale_grad_clip,
        speed_weight=1.0,
        safe_weight=cfg.ats_safe_weight,
        error_threshold=cfg.ats_error_threshold,
        barrier_sharpness=cfg.ats_barrier_sharpness,
        horizon_steps=min(int(cfg.ats_horizon_steps), int(cfg.collect_steps)),
        rot_weight=cfg.ats_rot_weight,
    )
    return make_ats_step(
        raw_env=raw_env,
        policy_apply_fn=model.apply,
        ref_poly_base=ref_poly_base,
        cfg=ats_cfg,
    )


def _rollout_tracking_rmse(
    raw_env: StateTrajTrackingEnv, rollout: dict[str, Any]
) -> float:
    """Mean position-error RMSE of the rollout against the reference trajectory."""
    positions = np.asarray(rollout["p1"])
    ref_traj = np.asarray(rollout.get("ref_traj", raw_env.ref_traj))
    init_idx = np.asarray(rollout["init_ref_idx"]).astype(np.int64)
    time_scale = float(np.asarray(rollout.get("time_scale", raw_env.init_time_scale)))
    ref_pos = ref_traj[:, TrajColumns.POS.slice]
    if "time1" in rollout:
        time_abs = np.asarray(rollout["time1"]) + init_idx[None, :] * raw_env.dt
        cycle_duration = float(raw_env.T_raw) * time_scale
        ref_indices = np.floor(np.mod(time_abs, cycle_duration + 1e-6) / raw_env.dt).astype(np.int64)
    else:
        num_steps = positions.shape[0]
        ref_indices = init_idx[None, :] + np.arange(num_steps)[:, None] + 1
    ref_indices = np.clip(ref_indices, 0, ref_pos.shape[0] - 1)
    err = np.linalg.norm(positions - ref_pos[ref_indices], axis=-1)
    return float(np.sqrt(np.mean(err ** 2)))


def update_time_scale_with_ats(
    raw_env: StateTrajTrackingEnv,
    model: MLP,
    params: Any,
    residual_params: dict[str, Any],
    rollout: dict[str, Any],
    current_time_scale: float,
    cfg: PipelineConfig,
    ats_step: Callable | None = None,
) -> tuple[float, dict[str, float]]:
    """Closed-loop sensitivity ATS update along the real rollout (paper Eq. 8-11).

    The smooth quadratic barrier inside ``make_ats_step`` is responsible for
    the safety behavior: when the rollout error exceeds ``ats_error_threshold``
    by a non-trivial margin, the safe term in the potential dominates the
    speed term and the gradient pushes ``beta`` *down* (i.e. alpha *up*). No
    external clamping is applied here.
    """
    ats_step = ats_step or build_ats_step(raw_env, model, cfg)
    start = time.perf_counter()
    ats_buffer = flatten_rollout_to_buffer(
        rollout, raw_env, horizon=int(min(cfg.ats_horizon_steps, cfg.collect_steps))
    )

    dispatch_start = time.perf_counter()
    proposed_alpha, loss, grad = ats_step(
        params,
        residual_params,
        ats_buffer,
        jnp.asarray(current_time_scale, dtype=jnp.float32),
    )
    block_until_ready_tree((proposed_alpha, loss, grad))
    dispatched_s = time.perf_counter() - dispatch_start

    grad_f = float(np.asarray(grad))
    clipped_grad = float(np.clip(grad_f, -cfg.time_scale_grad_clip, cfg.time_scale_grad_clip))
    next_alpha = float(np.asarray(proposed_alpha))

    seconds = time.perf_counter() - start
    info = {
        "previous_time_scale": float(current_time_scale),
        "proposed_time_scale": next_alpha,
        "next_time_scale": next_alpha,
        "ats_loss": float(np.asarray(loss)),
        "ats_grad": grad_f,
        "ats_grad_clipped": clipped_grad,
        "ats_dispatch_s": dispatched_s,
        "wall_time_s": seconds,
        "rollout_tracking_rmse": _rollout_tracking_rmse(raw_env, rollout),
        "ats_error_threshold": float(cfg.ats_error_threshold),
    }
    return next_alpha, info


def warmup_pipeline_jit(
    *,
    learner_raw: StateTrajTrackingEnv,
    learner_env: VecEnv,
    real_raw: StateTrajTrackingEnv,
    model: MLP,
    train_state: TrainState,
    cfg: PipelineConfig,
    key: jax.Array,
    current_time_scale: float,
    ats_step: Callable | None,
) -> float:
    """Compile the fixed-shape JAX kernels before timed policy versions start."""
    start = time.perf_counter()
    key_rollout, key_reset, key_train = jax.random.split(key, 3)

    def _warm_residual(rollout, key_seed):
        dataset = make_residual_dataset(
            rollout, mass=float(real_raw.quadrotor._mass), dt=float(real_raw.dt)
        )
        return train_residual_model(
            dataset,
            num_models=cfg.residual_models,
            epochs=cfg.residual_epochs,
            batch_size=cfg.residual_batch_size,
            dt=float(real_raw.dt),
            spectral_lambda=cfg.residual_spectral_lambda,
            **real_raw.residual_kwargs,
        )[0]

    def _warm_ats(params, residual, rollout, alpha):
        if ats_step is None:
            return None
        buffer = flatten_rollout_to_buffer(
            rollout, real_raw,
            horizon=int(min(cfg.ats_horizon_steps, cfg.collect_steps)),
        )
        proposed, _, _ = ats_step(params, residual, buffer, alpha)
        jax.block_until_ready(proposed)
        return float(np.asarray(proposed))

    def _warm_bptt(train_state_in, residual, init_alpha, key_in, rollout_in=None):
        ref_args_local = make_ref_args(learner_raw, init_alpha)
        env_state, obs, _ = _reset_train_env(
            learner_env, learner_raw,
            num_envs=cfg.policy_envs, key=key_in, ref_args=ref_args_local,
            rollout=rollout_in, cfg=cfg,
        )
        result = train_bptt(
            env=learner_env,
            env_state=env_state,
            obs=obs,
            train_state=train_state_in,
            num_epochs=cfg.policy_epochs,
            num_steps_per_epoch=learner_raw.max_steps_in_episode,
            num_envs=cfg.policy_envs,
            res_model_params=residual,
            key=key_in,
            fixed_ref_traj=ref_args_local[0],
            init_time_scale=init_alpha,
        )
        jax.block_until_ready(result["metrics"])
        return result["runner_state"].train_state

    # Iteration 0: collect → train residual → ATS → BPTT.
    warm_rollout = rollout_real_world(
        real_raw, model, train_state.params,
        num_envs=1, num_steps=cfg.collect_steps,
        key=key_rollout, wind=cfg.wind, time_scale=current_time_scale,
    )
    warm_residual = _warm_residual(warm_rollout, 0)
    proposed = _warm_ats(
        train_state.params, warm_residual, warm_rollout,
        jnp.asarray(current_time_scale, dtype=jnp.float32),
    )
    first_train_time_scale = (
        proposed if proposed is not None
        else max(cfg.min_time_scale, min(float(learner_raw.init_time_scale), current_time_scale * 0.85))
    )
    warmed_train_state = _warm_bptt(
        train_state, warm_residual, first_train_time_scale, key_train,
        rollout_in=warm_rollout,
    )

    # Iteration 1: covers the post-policy-update params layout for version 1.
    warm_rollout_fast = rollout_real_world(
        real_raw, model, warmed_train_state.params,
        num_envs=1, num_steps=cfg.collect_steps,
        key=jax.random.fold_in(key_rollout, 1),
        wind=cfg.wind, time_scale=first_train_time_scale,
    )
    warm_residual_fast = _warm_residual(warm_rollout_fast, 1)
    proposed_fast = _warm_ats(
        warmed_train_state.params, warm_residual_fast, warm_rollout_fast,
        jnp.asarray(first_train_time_scale, dtype=jnp.float32),
    )
    second_train_time_scale = (
        proposed_fast if proposed_fast is not None
        else max(cfg.min_time_scale, min(float(learner_raw.init_time_scale), first_train_time_scale * 0.85))
    )
    _warm_bptt(
        warmed_train_state, warm_residual_fast, second_train_time_scale,
        jax.random.fold_in(key_train, 1), rollout_in=warm_rollout_fast,
    )

    return time.perf_counter() - start


def compute_eval_metrics(
    raw_env: StateTrajTrackingEnv,
    rollout: dict[str, np.ndarray],
    lap_close_threshold: float,
) -> dict[str, float]:
    positions = rollout["p1"]
    velocities = rollout["v1"]
    command_actions = rollout["command_action"]
    rewards = rollout["reward"]
    init_idx = rollout["init_ref_idx"].astype(np.int64)
    ref_traj = np.asarray(rollout.get("ref_traj", raw_env.ref_traj))
    time_scale = float(np.asarray(rollout.get("time_scale", raw_env.init_time_scale)))
    ref_pos = ref_traj[:, TrajColumns.POS.slice]
    ref_vel = ref_traj[:, TrajColumns.VEL.slice]
    num_steps, num_envs, _ = positions.shape
    if "time1" in rollout:
        time_abs = rollout["time1"] + init_idx[None, :] * raw_env.dt
        cycle_duration = float(raw_env.T_raw) * time_scale
        ref_indices = np.floor(np.mod(time_abs, cycle_duration + 1e-6) / raw_env.dt).astype(np.int64)
    else:
        ref_indices = init_idx[None, :] + np.arange(num_steps)[:, None] + 1
    ref_indices = np.clip(ref_indices, 0, ref_pos.shape[0] - 1)
    ref_for_time = ref_pos[ref_indices]
    err_norm = np.linalg.norm(positions - ref_for_time, axis=-1)
    speed = np.linalg.norm(velocities, axis=-1)

    p0 = ref_pos[0]
    v0 = ref_vel[0]
    # The closest sampled point to a loop closure can be up to half a simulator
    # step away. Scale the position tolerance with reference speed so fast time
    # scales do not alias to a later recurrence of the same loop.
    lap_pos_threshold = max(lap_close_threshold, 0.5 * float(np.linalg.norm(v0)) * raw_env.dt)
    close_to_start = np.logical_and(
        np.linalg.norm(ref_pos - p0[None, :], axis=-1) <= lap_pos_threshold,
        np.linalg.norm(ref_vel - v0[None, :], axis=-1) <= lap_close_threshold,
    )
    min_separation = max(1, int(1.0 / raw_env.dt))
    loop_candidates = np.flatnonzero(
        close_to_start & (np.arange(ref_pos.shape[0]) >= min_separation)
    )
    if loop_candidates.size:
        first_gap = np.flatnonzero(np.diff(loop_candidates) > 1)
        first_region_end = int(first_gap[0] + 1) if first_gap.size else int(loop_candidates.size)
        first_region = loop_candidates[:first_region_end]
        start_pos_dist = np.linalg.norm(ref_pos[first_region] - p0[None, :], axis=-1)
        start_vel_dist = np.linalg.norm(ref_vel[first_region] - v0[None, :], axis=-1)
        lap_ref_idx = int(first_region[np.argmin(start_pos_dist + start_vel_dist)])
    else:
        lap_ref_idx = int(ref_pos.shape[0] - 2)

    lap_time = float(lap_ref_idx * raw_env.dt)
    rollout_time = float(num_steps * raw_env.dt)
    completion_rate = float(rollout_time >= lap_time)
    return {
        "lap_time": lap_time,
        "completion_rate": completion_rate,
        "lap_ref_idx": float(lap_ref_idx),
        "time_scale": time_scale,
        "tracking_error_norm": float(np.mean(err_norm)),
        "tracking_rmse": float(np.sqrt(np.mean(err_norm**2))),
        "tracking_error_p95": float(np.percentile(err_norm, 95.0)),
        "tracking_error_max": float(np.max(err_norm)),
        "mean_speed": float(np.mean(speed)),
        "max_speed": float(np.max(speed)),
        **_level_metrics(raw_env, rollout, command_actions),
        "mean_return": float(np.mean(np.sum(rewards, axis=0))),
    }


def _level_metrics(raw_env, rollout, command_actions) -> dict[str, float]:
    """Command metrics; at the acc level also the heading error [deg] where the yaw cost is ungated
    (all steps for yaw_target fixed, d >= 0.5 m from the look-at point otherwise)."""
    if "psi1" not in rollout:
        omega_cmd = np.linalg.norm(command_actions[..., 1:4], axis=-1)
        omega_feedback = np.linalg.norm(rollout["omega1"], axis=-1)
        thrust_cmd = command_actions[..., 0]
        return {
            "mean_omega_cmd_norm": float(np.mean(omega_cmd)),
            "max_omega_cmd_norm": float(np.max(omega_cmd)),
            "mean_omega_feedback_norm": float(np.mean(omega_feedback)),
            "max_omega_feedback_norm": float(np.max(omega_feedback)),
            "mean_thrust_cmd": float(np.mean(thrust_cmd)),
            "max_thrust_cmd": float(np.max(thrust_cmd)),
        }
    acc_cmd = np.linalg.norm(command_actions[..., :3], axis=-1)
    p, psi = rollout["p1"].reshape(-1, 3), rollout["psi1"].reshape(-1)
    target = [yaw_target_dir(pk, raw_env.yaw_point) for pk in p]
    err = np.degrees(np.abs(wrap(psi - np.array([np.arctan2(t[1], t[0]) for t, _ in target]))))
    err = err[np.array([g >= 1.0 for _, g in target])]
    err = err if err.size else np.full(1, np.nan)
    return {
        "mean_acc_cmd_norm": float(np.mean(acc_cmd)),
        "max_acc_cmd_norm": float(np.max(acc_cmd)),
        "yaw_err_mean_deg": float(np.mean(err)),
        "yaw_err_p95_deg": float(np.percentile(err, 95.0)),
        "yaw_err_max_deg": float(np.max(err)),
    }




def build_collection_row(
    version: int,
    raw_env: StateTrajTrackingEnv,
    rollout: dict[str, np.ndarray],
    lap_close_threshold: float,
    dataset_size: int,
    collection_s: float,
    residual_train_s: float,
    policy_train_s: float,
    ats_time_scale_s: float,
    iteration_total_s: float,
    ats_info: dict[str, float] | None = None,
) -> dict[str, Any]:
    metric = compute_eval_metrics(raw_env, rollout, lap_close_threshold)
    ats_defaults = {
        "ats_previous_time_scale": np.nan,
        "ats_proposed_time_scale": np.nan,
        "ats_next_time_scale": np.nan,
        "ats_loss": np.nan,
        "ats_grad": np.nan,
        "ats_grad_clipped": np.nan,
    }
    if ats_info is not None:
        ats_defaults.update(
            {
                "ats_previous_time_scale": ats_info.get("previous_time_scale", np.nan),
                "ats_proposed_time_scale": ats_info.get("proposed_time_scale", np.nan),
                "ats_next_time_scale": ats_info.get("next_time_scale", np.nan),
                "ats_loss": ats_info.get("ats_loss", np.nan),
                "ats_grad": ats_info.get("ats_grad", np.nan),
                "ats_grad_clipped": ats_info.get("ats_grad_clipped", np.nan),
            }
        )
    return {
        "policy_version": version,
        **metric,
        **ats_defaults,
        "dataset_size": int(dataset_size),
        "collection_s": collection_s,
        "residual_train_s": residual_train_s,
        "ats_time_scale_s": ats_time_scale_s,
        "policy_train_s": policy_train_s,
        "eval_s": 0.0,
        "iteration_total_s": iteration_total_s,
    }

