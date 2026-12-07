"""Charpi drone model, diagonal figure-8 reference and configs."""
import numpy as np
import pytest

from lafr.objects import Quadrotor


def test_charpi_model():
    q = Quadrotor.from_name("charpi")
    assert q._mass == pytest.approx(1.279)
    assert 4 * q._thrust_min == pytest.approx(9.4202, abs=1e-3)   # T(0.15)
    assert 4 * q._thrust_max == pytest.approx(42.4746, abs=1e-3)  # T(0.80)
    assert np.allclose(q._omega_max, [6.0, 6.0, 6.0])


def test_unknown_drone_name():
    with pytest.raises(ValueError, match="charpi"):
        Quadrotor.from_name("nope")


def make_charpi_env(**kw):
    from lafr.envs.state_traj_tracking_env import StateTrajTrackingEnv

    return StateTrajTrackingEnv(
        max_steps_in_episode=10,
        quad_obj=Quadrotor.from_name("charpi"),
        ref_size=(4.0, 2.0),
        ref_yaw_deg=45.0,
        ref_center=(0.0, 0.0, 1.2),
        **kw,
    )


def test_charpi_reference_footprint():
    from lafr.objects import TrajColumns

    env = make_charpi_env()
    lap = int(8.33 / env.dt)
    p = np.asarray(env.ref_traj[:lap, TrajColumns.POS.slice])
    v = np.asarray(env.ref_traj[:lap, TrajColumns.VEL.slice])
    assert np.allclose(np.ptp(p[:, :2], axis=0), [3.66, 3.66], atol=0.01)
    assert np.allclose(p[0], [0.0, 0.0, 1.2], atol=1e-3)
    assert np.allclose(p[:, 2], 1.2, atol=1e-4)
    assert np.linalg.norm(v, axis=1).max() == pytest.approx(2.11, abs=0.02)


def test_default_reference_unchanged(tracking_env):
    from lafr.objects import TrajColumns

    p = np.asarray(tracking_env.ref_traj[:, TrajColumns.POS.slice])
    assert np.allclose(p.min(0)[:2], [-0.8, -0.9095], atol=1e-3)


def test_charpi_cfg_env():
    import yaml

    from lafr import LAFR_PATH
    from lafr.online_learning.env_setup import make_raw_env

    cfg = yaml.safe_load(open(f"{LAFR_PATH}/cfg/online_charpi.yaml"))
    env = make_raw_env(cfg, high_fidelity=False, forward_residual=False, from_start=True, max_steps=10)
    assert env.observation_space.shape == (26,)
    assert float(env.hovering_action[0]) == pytest.approx(1.279 * 9.81, abs=1e-3)
    assert cfg["ats_error_threshold"] == 0.35 and cfg["wind"] == [0.0, 0.0, 0.0]
    assert cfg["plant_high_fidelity"] is False
    from lafr.objects import TrajColumns

    base = yaml.safe_load(open(f"{LAFR_PATH}/cfg/base_charpi.yaml"))
    assert cfg["env"]["ref_yaw_deg"] == base["env"]["ref_yaw_deg"] == 135.0  # other diagonal (room layout)
    p = np.asarray(env.ref_traj[: int(8.33 / env.dt), TrajColumns.POS.slice])
    assert np.abs(p[:, :2]).max() < 1.84 and np.allclose(p[0], [0, 0, 1.2], atol=1e-3)
    _, _, vt = np.linalg.svd(p[:, :2] - p[:, :2].mean(0))  # long axis of the 4 x 2 m footprint
    assert abs(np.degrees(np.arctan2(vt[0, 1], vt[0, 0])) % 180.0 - 135.0) < 2.0


def test_hover_bias_init_starts_at_hover():
    import jax
    import jax.numpy as jnp

    from lafr.modules.mlp import MLP, add_output_bias

    model = MLP(feature_list=[26, 8, 4])
    params = add_output_bias(model.init(jax.random.PRNGKey(0), jnp.zeros(26)), jnp.array([12.547, 0, 0, 0]))
    assert np.allclose(model.apply(params, jnp.zeros(26)), [12.547, 0, 0, 0], atol=1e-5)
