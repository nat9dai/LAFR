"""Shared test fixtures."""

import jax
import pytest
import yaml
from flax.core import FrozenDict

from lafr import LAFR_PATH
from lafr.envs.state_traj_tracking_env import (
    ObsConfig,
    RewardWeights,
    StateTrajTrackingEnv,
)
from lafr.objects import Quadrotor


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


@pytest.fixture
def tracking_env():
    cfg = load_yaml(f"{LAFR_PATH}/cfg/base.yaml")
    env_cfg = cfg.get("env", {})
    policy_cfg = cfg.get("policy", {})
    dr_cfg = env_cfg.get("domain_randomrization", env_cfg.get("domain_randomization", {}))
    dyn_cfg = {
        "high_fidelity_forward": bool(env_cfg.get("high_fidelity_forward", False)),
        "forward_residual": bool(env_cfg.get("forward_residual", False)),
        "backprop_residual": bool(env_cfg.get("backprop_residual", False)),
    }
    return StateTrajTrackingEnv(
        max_steps_in_episode=50,
        dt=float(env_cfg.get("dt", 0.02)),
        delay=float(env_cfg.get("delay", 0.02)),
        quad_obj=Quadrotor.from_name(env_cfg.get("drone_name", "kolibri"), dyn_cfg),
        yaw_scale=float(dr_cfg.get("yaw_scale", 0.1)),
        pitch_roll_scale=float(dr_cfg.get("pitch_roll_scale", 0.1)),
        position_std=float(dr_cfg.get("position_std", 0.3)),
        velocity_std=float(dr_cfg.get("velocity_std", 0.5)),
        omega_std=float(dr_cfg.get("omega_std", 0.1)),
        velocity_scale_std=float(dr_cfg.get("velocity_scale_std", 2.0)),
        from_start=False,
        init_time_scale=float(env_cfg.get("init_time_scale", 1.0)),
        min_time_scale=float(env_cfg.get("min_time_scale", 1.0)),
        obs_config=ObsConfig(**policy_cfg.get("obs_config", {})),
        reward_weights=RewardWeights(**policy_cfg.get("reward_config", {}).get("tracking", {})),
        nan_guard=bool(env_cfg.get("nan_guard", False)),
    )


@pytest.fixture
def rng_key():
    return jax.random.PRNGKey(42)


@pytest.fixture
def empty_res_params():
    return FrozenDict({})
