"""Environment, policy, and reference-trajectory setup for the online loop.

Builds the high-fidelity rollout env, the lower-fidelity learner env, the
policy MLP + train state, the reference-time-scale schedule, and the
``run_base_training`` shim that chains base-policy training into the pipeline.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax.training.train_state import TrainState

from lafr.envs.state_traj_tracking_env import (
    ObsConfig,
    RewardWeights,
    StateTrajTrackingEnv,
)
from lafr.envs.acc_tracking_env import env_class
from lafr.envs.wrappers import LogWrapper, MinMaxObservationWrapper, VecEnv
from lafr.modules import MLP
from lafr.objects import Quadrotor, TrajColumns
from lafr.online_learning.tui import CONSOLE
from lafr.scripts.train import train_base_policy


def build_obs_config(policy_cfg: dict[str, Any]) -> ObsConfig:
    return ObsConfig(**policy_cfg.get("obs_config", {}))


def build_reward_weights(policy_cfg: dict[str, Any]) -> RewardWeights:
    reward_cfg = policy_cfg.get("reward_config", {})
    return RewardWeights(**reward_cfg.get("tracking", {}))


def make_raw_env(
    online_cfg: dict[str, Any],
    *,
    high_fidelity: bool,
    forward_residual: bool,
    from_start: bool,
    max_steps: int | None = None,
) -> StateTrajTrackingEnv:
    env_cfg = online_cfg.get("env", {})
    policy_cfg = online_cfg.get("policy", {})
    dr_cfg = env_cfg.get("domain_randomrization", env_cfg.get("domain_randomization", {}))
    dyn_cfg = {
        "high_fidelity_forward": bool(high_fidelity),
        "forward_residual": bool(forward_residual),
        "backprop_residual": bool(env_cfg.get("backprop_residual", False)),
    }
    quad = Quadrotor.from_name(env_cfg.get("drone_name", "kolibri"), dyn_cfg)
    steps = int(max_steps if max_steps is not None else env_cfg.get("max_epochs", 75))
    cls, extra = env_class(env_cfg, dyn_cfg)
    return cls(**extra,
        max_steps_in_episode=steps,
        dt=float(env_cfg.get("dt", 0.02)),
        delay=float(env_cfg.get("delay", 0.02)),
        quad_obj=quad,
        yaw_scale=float(dr_cfg.get("yaw_scale", 0.1)),
        pitch_roll_scale=float(dr_cfg.get("pitch_roll_scale", 0.1)),
        position_std=float(dr_cfg.get("position_std", 0.3)),
        velocity_std=float(dr_cfg.get("velocity_std", 0.5)),
        omega_std=float(dr_cfg.get("omega_std", 0.1)),
        velocity_scale_std=float(dr_cfg.get("velocity_scale_std", 2.0)),
        from_start=from_start,
        init_time_scale=float(env_cfg.get("init_time_scale", 1.0)),
        min_time_scale=float(env_cfg.get("min_time_scale", 1.0)),
        obs_config=build_obs_config(policy_cfg),
        reward_weights=build_reward_weights(policy_cfg),
        nan_guard=bool(env_cfg.get("nan_guard", False)),
        ref_size=env_cfg.get("ref_size"),
        ref_yaw_deg=float(env_cfg.get("ref_yaw_deg", 0.0)),
        ref_center=env_cfg.get("ref_center"),
        ref_file=env_cfg.get("ref_file"),
    )


def wrap_train_env(raw_env: StateTrajTrackingEnv) -> VecEnv:
    return VecEnv(LogWrapper(MinMaxObservationWrapper(raw_env)))


def run_base_training(args: argparse.Namespace) -> str:
    """Train a base tracking policy and return the saved policy_params dir."""
    base_args = argparse.Namespace(
        task="tracking",
        log_dir=args.base_log_dir,
        cfg=args.base_cfg,
        seed=int(args.seed),
        num_envs=8 if args.smoke else None,
        num_epochs=2 if args.smoke else None,
        lr=None,
        no_rerun=True,
        yaw_target=args.yaw_target,
    )
    CONSOLE.print(f"[bold cyan]Base-policy training[/bold cyan] using cfg={args.base_cfg}")
    run_dir = train_base_policy(base_args)
    return str(run_dir / "policy_params")


def init_policy(
    obs_dim: int,
    action_dim: int,
    policy_cfg: dict[str, Any],
    key: jax.Array,
    checkpoint: Path | None,
) -> tuple[MLP, Any, list[int]]:
    hidden_dims = [int(x) for x in policy_cfg.get("hidden_dims", [256, 256])]
    feature_list = [obs_dim, *hidden_dims, action_dim]
    model = MLP(feature_list=feature_list)

    if checkpoint is not None and checkpoint.exists():
        template = {
            "params": model.init(key, jnp.zeros(obs_dim)),
            "feature_list": np.array(feature_list),
            "task": np.array(list("tracking".encode())),
            "time_scale": np.asarray(1.0, dtype=np.float32),
        }
        checkpointer = ocp.PyTreeCheckpointer()

        def restore(item):
            # restore_args from the template: place arrays on this machine's device, not the saved
            # one (a GPU-saved checkpoint otherwise fails on a CPU-only JAX, e.g. the Jetson).
            return checkpointer.restore(os.path.abspath(checkpoint), item=item,
                                        restore_args=ocp.checkpoint_utils.construct_restore_args(item))

        try:
            restored = restore(template)
        except ValueError as exc:
            if "time_scale" not in str(exc):
                raise
            restored = restore({key: value for key, value in template.items() if key != "time_scale"})
        restored_feature_list = [int(x) for x in restored.get("feature_list", feature_list)]
        if restored_feature_list != feature_list:
            raise ValueError(
                f"Checkpoint feature_list {restored_feature_list} does not match "
                f"online tracking feature_list {feature_list}."
            )
        print(f"Loaded base policy from {checkpoint}")
        return model, restored["params"], restored_feature_list

    params = model.init(key, jnp.zeros(obs_dim))
    print("No base policy checkpoint found; initialized a fresh policy.")
    return model, params, feature_list


def make_train_state(model: MLP, params: Any, lr: float) -> TrainState:
    tx = optax.adam(float(lr))
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def make_ref_args(raw_env: StateTrajTrackingEnv, time_scale: float) -> tuple[jax.Array, jax.Array]:
    """Build the precomputed reference tuple consumed by env reset/step."""
    ref_poly = getattr(raw_env, "ref_poly", None)
    scale = jnp.asarray(time_scale, dtype=jnp.float32)
    if ref_poly is None:
        return raw_env.ref_traj, scale
    ref_poly_scaled, _ = ref_poly.with_time_scale(scale).precompute(raw_env.dt)
    return ref_poly_scaled.ref_traj, scale


def remap_state_reference_phase(
    raw_env: StateTrajTrackingEnv,
    state: Any,
    *,
    previous_time_scale: float | None,
    next_time_scale: float,
) -> Any:
    """Keep reference phase continuous when ATS changes the reference scale."""
    if state is None or previous_time_scale is None:
        return state
    if abs(float(previous_time_scale) - float(next_time_scale)) < 1e-7:
        return state

    dt = jnp.asarray(raw_env.dt, dtype=jnp.float32)
    old_scale = jnp.asarray(previous_time_scale, dtype=jnp.float32)
    new_scale = jnp.asarray(next_time_scale, dtype=jnp.float32)
    raw_duration = jnp.asarray(raw_env.T_raw, dtype=jnp.float32)

    old_abs_time = state.time + state.init_ref_traj_idx.astype(jnp.float32) * dt
    raw_phase_time = jnp.mod(old_abs_time, raw_duration * old_scale + 1e-6) / old_scale
    new_cycle_time = jnp.mod(raw_phase_time, raw_duration) * new_scale

    return state.replace(
        time=new_cycle_time,
        init_ref_traj_idx=jnp.zeros_like(state.init_ref_traj_idx),
    )


def find_reference_lap_time(raw_env: StateTrajTrackingEnv, lap_close_threshold: float) -> float:
    """Return the first closed-loop lap time of the unscaled reference."""
    ref_traj = np.asarray(raw_env.ref_traj)
    ref_pos = ref_traj[:, TrajColumns.POS.slice]
    ref_vel = ref_traj[:, TrajColumns.VEL.slice]
    p0 = ref_pos[0]
    v0 = ref_vel[0]
    lap_pos_threshold = max(lap_close_threshold, 0.5 * float(np.linalg.norm(v0)) * raw_env.dt)
    close_to_start = np.logical_and(
        np.linalg.norm(ref_pos - p0[None, :], axis=-1) <= lap_pos_threshold,
        np.linalg.norm(ref_vel - v0[None, :], axis=-1) <= lap_close_threshold,
    )
    min_separation = max(1, int(1.0 / raw_env.dt))
    candidates = np.flatnonzero(close_to_start & (np.arange(ref_pos.shape[0]) >= min_separation))
    if candidates.size == 0:
        return float((ref_pos.shape[0] - 2) * raw_env.dt)
    first_gap = np.flatnonzero(np.diff(candidates) > 1)
    first_region_end = int(first_gap[0] + 1) if first_gap.size else int(candidates.size)
    first_region = candidates[:first_region_end]
    dist = np.linalg.norm(ref_pos[first_region] - p0[None, :], axis=-1)
    dist += np.linalg.norm(ref_vel[first_region] - v0[None, :], axis=-1)
    return float(first_region[int(np.argmin(dist))] * raw_env.dt)


def make_time_scale_schedule(
    lap_time_schedule: tuple[float, ...],
    *,
    base_lap_time: float,
    min_time_scale: float,
    max_time_scale: float,
) -> list[float]:
    return [
        float(np.clip(lap_time / base_lap_time, min_time_scale, max_time_scale))
        for lap_time in lap_time_schedule
    ]
