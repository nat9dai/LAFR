"""Acc level: point mass, yaw targets, obs parity, chunk -> rollout -> residual/ATS, residual fit."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from lafr import LAFR_PATH
from lafr.modules import MLP
from lafr.modules.acc_residual_module import acc_residual
from lafr.objects.point_mass import PointMassState, point_mass_rk4
from lafr.online_learning import sitl_bridge as sb
from lafr.online_learning import sitl_flight as sf
from lafr.online_learning.env_setup import make_raw_env
from lafr.online_learning.pipeline import (
    _sample_anchored_train_state,
    make_residual_dataset,
    rollout_real_world,
    train_residual_model,
    update_time_scale_with_ats,
)

H = 20
CFG = f"{LAFR_PATH}/cfg/online_charpi_acc.yaml"


def acc_env(yaw="centre", yaw_delay=0.0, **kw):
    cfg = yaml.safe_load(open(CFG))
    cfg["env"]["yaw_target"] = yaw
    cfg["env"]["yaw_delay"] = yaw_delay  # pinned, so these tests do not follow the flight cfg's value
    return make_raw_env(cfg, high_fidelity=False, from_start=True, **{"forward_residual": False, "max_steps": H + 1, **kw})


def test_point_mass_lags_match_closed_form():
    k_a, k_psi, dt = jnp.array([6.0, 6.0, 17.5]), 2.5, 0.02
    s = point_mass_rk4(PointMassState(), jnp.array([1.0, -2.0, 3.0]), 1.0, k_a, k_psi, dt)
    assert np.allclose(s.a, np.array([1.0, -2.0, 3.0]) * (1 - np.exp(-np.asarray(k_a) * dt)), atol=1e-3)  # RK4 vs exact
    assert float(s.psi) == pytest.approx(1 - np.exp(-k_psi * dt), abs=1e-5)
    # Heading error across +-pi takes the short way and stays wrapped.
    s = point_mass_rk4(PointMassState(psi=jnp.array(3.138)), jnp.zeros(3), -3.0, k_a, k_psi, dt)
    assert -np.pi < float(s.psi) < -3.13


def test_yaw_target_at_and_near_centre():
    c = np.zeros(2)
    assert np.allclose(sf.yaw_target_dir(np.zeros(3), None)[0], [1, 0])
    t, g = sf.yaw_target_dir(np.zeros(3), c)
    assert np.allclose(t, [1, 0]) and g == 0.0  # at the centre: arbitrary target, cost off
    t, g = sf.yaw_target_dir(np.array([1e-4, 0, 1.2]), c)
    assert np.allclose(t, [-1, 0], atol=1e-3) and g == pytest.approx(2e-4, rel=1e-3)
    t, g = sf.yaw_target_dir(np.array([0, -2.0, 1.2]), c)
    assert np.allclose(t, [0, 1]) and g == 1.0
    env = acc_env()
    for p in ([0.0, 0.0, 1.2], [1e-5, -1e-5, 1.2], [0.3, 0.0, 1.2]):
        grad = jax.grad(lambda q: env.yaw_cost(q))(PointMassState(p=jnp.array(p), psi=jnp.array(0.4)))
        assert np.allclose(grad.p, 0.0) and np.isfinite(grad.psi), p  # the cost trains the heading only
    # Gated cost is ~0 on both sides of the centre, where the target flips.
    for x in (-1e-3, 1e-3):
        assert float(env.yaw_cost(PointMassState(p=jnp.array([x, 0, 1.2]), psi=jnp.array(0.0)))) < 0.01


def test_corner_target_is_off_the_path():
    from lafr.objects import TrajColumns

    env = acc_env("corner")
    assert np.allclose(env.yaw_point, [2.0, 2.0])
    p = np.asarray(env.ref_traj[: int(8.34 / env.dt), TrajColumns.POS.slice])
    t, g = zip(*(sf.yaw_target_dir(pk, env.yaw_point) for pk in p))
    bearing = np.unwrap(np.arctan2(np.array(t)[:, 1], np.array(t)[:, 0]))
    assert min(g) == 1.0 and np.degrees(np.ptp(bearing)) < 90.0  # never faded, no flip


def test_heading_command_is_relative_and_wrapped():
    assert sf.heading_command(1.2, np.zeros(2)) == pytest.approx(1.2)  # untrained head holds the heading
    turn = np.arctan2(np.tanh(1.0), 1.0)
    assert sf.heading_command(3.0, np.array([0.0, 1.0])) == pytest.approx(3.0 + turn - 2 * np.pi)  # wrapped
    big = np.array([[-50, -50, 50, 3], [1e-3, -1e-3, 0, -50]])  # any output: |turn| < 79 deg, no flip at 1 + h0 <= 0
    assert np.all(np.abs(sf.heading_command(0.0, big)) < np.radians(79.0))
    assert sf.heading_command(0.0, np.array([-50, 1e-3])) > 0 > sf.heading_command(0.0, np.array([-50, -1e-3]))
    assert float(sf.heading_command(jnp.array(3.0), jnp.array([0.0, 1.0]), jnp)) == pytest.approx(
        sf.heading_command(3.0, np.array([0.0, 1.0])), abs=1e-6)


@pytest.fixture(scope="module")
def setup():
    plant = acc_env()
    learner = acc_env(forward_residual=True, max_steps=10)
    model = MLP(feature_list=[21, 32, 32, 5])
    params = model.init(jax.random.PRNGKey(0), jnp.zeros(21))
    sim = rollout_real_world(plant, model, params, num_envs=1, num_steps=H, key=jax.random.PRNGKey(1),
                             wind=(0.0, 0.0, 0.0), time_scale=1.0)
    return plant, learner, model, params, sim


def rotz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def sim_to_chunk(sim):
    """The K = H + 1 records lafr_acc_node writes, from a simulated rollout."""
    first = lambda x: np.asarray(x)[:, 0]
    cat = lambda k0, k1: np.concatenate([first(sim[k0]), first(sim[k1])[-1:]])
    pad = np.zeros((1, 5))
    return {
        "stamp": 0.02 * np.arange(H + 1), "phase_t": cat("time0", "time1"), "p": cat("p0", "p1"),
        "R": np.stack([rotz(x) for x in cat("psi0", "psi1")]), "v": cat("v0", "v1"), "omega": np.zeros((H + 1, 3)),
        "a": cat("a0", "a1"),
        "last_actions": np.concatenate([first(sim["last_actions0"]), np.asarray(sim["final_state"].last_actions)[:1]]),
        "command": np.concatenate([first(sim["command_action"]), pad]),
        "applied": np.concatenate([first(sim["applied_action"]), pad]),
        "version": np.asarray(0), "alpha": np.asarray(1.0),
    }


def test_obs_parity_with_env(setup, tmp_path):
    from lafr.envs.wrappers import MinMaxObservationWrapper
    from lafr.online_learning.env_setup import make_ref_args

    plant, _, _, params, _ = setup
    b = sb.make_bundle(0, params, plant, 0.8, [1.0, 1.0, 1.0])
    b = sf.load_bundle(sf.save_bundle(tmp_path, b))
    assert b.acc_lag.shape == (3,) and np.allclose(b.yaw_point, [0, 0]) and b.hover_action.shape == (5,)
    state, _ = plant.reset(jax.random.PRNGKey(3))
    qs = state.quadrotor_state.replace(p=jnp.array([0.7, -0.4, 1.1]), psi=jnp.array(2.5))
    last = jnp.array([[1.0, -2.0, 0.5, 0.3, -0.2]])
    st = state.replace(quadrotor_state=qs, time=jnp.float32(1.37), init_ref_traj_idx=jnp.int32(0), last_actions=last)
    _, obs_env = MinMaxObservationWrapper(plant).reset(None, st, make_ref_args(plant, 0.8))
    k = sf.ref_index(1.37, 0.8, plant.T_raw, plant.dt, len(b.ref_pos))
    obs = sf.bundle_obs(b, np.asarray(qs.p), rotz(2.5), np.asarray(qs.v), np.asarray(last), k)
    obs = sf.normalize_obs(obs, b.obs_low, b.obs_high)
    assert obs.shape == (21,) and np.allclose(obs, np.asarray(obs_env), atol=1e-5)


def test_chunk_rollout_feeds_residual_ats_and_anchoring(setup):
    plant, learner, model, params, sim = setup
    ro = sb.chunk_to_rollout(sim_to_chunk(sim), plant)
    for key in ("p0", "v0", "a0", "psi0", "p1", "v1", "psi1", "applied_action"):
        assert np.allclose(ro[key], sim[key], atol=1e-5), key
    data = make_residual_dataset(ro, mass=1.0, dt=plant.dt)
    psi_cmd = sf.heading_command(np.asarray(sim["psi0"])[:, 0], np.asarray(sim["applied_action"])[:, 0, 3:].T)
    assert data.shape == (H, 19) and np.allclose(data[:, 13], psi_cmd, atol=1e-5)
    residual, _ = train_residual_model(data, num_models=2, epochs=1, batch_size=8, **plant.residual_kwargs)
    cfg = SimpleNamespace(
        min_time_scale=0.25, time_scale_lr=0.4, time_scale_grad_clip=1.0, ats_safe_weight=3.0,
        ats_error_threshold=0.35, ats_barrier_sharpness=15.0, ats_horizon_steps=320, collect_steps=H,
        ats_rot_weight=0.05, policy_anchor_position_std=0.05, policy_anchor_velocity_std=0.1,
        policy_anchor_omega_std=0.05, policy_anchor_yaw_scale=0.05, policy_anchor_pitch_roll_scale=0.05,
    )
    alpha, _ = update_time_scale_with_ats(learner, model, params, residual, ro, 1.0, cfg)
    assert np.isfinite(alpha) and 0.25 <= alpha <= 1.0
    anchored = _sample_anchored_train_state(ro, learner, num_envs=8, key=jax.random.PRNGKey(2), cfg=cfg)
    assert anchored.env_state.quadrotor_state.psi.shape == (8,)


def test_residual_learns_a_constant_bias():
    """Rows flown with an extra -1 m/s^2 in z and +0.5 rad/s of yaw rate: the fit recovers both."""
    rng = np.random.default_rng(0)
    k_a, k_psi, dt, n = np.array([6.0, 6.0, 17.5]), 2.5, 0.02, 512
    p, v, a = rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    psi, a_cmd, psi_cmd = rng.uniform(-3, 3, n), rng.normal(size=(n, 3)) * 3, rng.uniform(-3, 3, n)
    step = jax.vmap(lambda *x: point_mass_rk4(PointMassState(*x[:4]), x[4], x[5], jnp.asarray(k_a), k_psi, dt,
                                              lambda *_: (jnp.array([0.0, 0.0, -1.0]), 0.5)))
    nxt = step(p, v, a, psi, a_cmd, psi_cmd)
    data = np.column_stack([p, v, a, psi, a_cmd, psi_cmd, np.asarray(nxt.v), np.asarray(nxt.psi)]).astype(np.float32)
    params, _ = train_residual_model(data, num_models=2, epochs=600, batch_size=128, spectral_lambda=0.0,
                                     lag_rates=(k_a, k_psi))
    a_res, r_res = acc_residual(params, *(jnp.asarray(x[0]) for x in (p, v, a, psi, a_cmd, psi_cmd)))
    assert np.allclose(a_res, [0, 0, -1], atol=0.2) and float(r_res) == pytest.approx(0.5, abs=0.15)


def test_yaw_delay_holds_the_setpoint_in_flight():
    """With yaw_delay the heading ignores a turn for n steps, then follows it as the no-delay model did."""
    turn_action = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0])  # zero acc, a left turn of atan(tanh(1)) rad
    traces = {}
    for delay in (0.0, 0.1):
        env = acc_env(yaw_delay=delay)
        state, _ = env.reset(jax.random.PRNGKey(0))
        qs = state.quadrotor_state.replace(psi=jnp.float32(0.0),
                                           psi_cmd_queue=jnp.zeros_like(state.quadrotor_state.psi_cmd_queue))
        state, psi = state.replace(quadrotor_state=qs), []
        for _ in range(8):
            state = env.step_dynamics_only(state, turn_action, None)
            psi.append(float(state.quadrotor_state.psi))
        traces[delay] = np.array(psi)
    assert acc_env(yaw_delay=0.1).n_yaw_delay == 5
    assert traces[0.0][0] > 0.0  # no delay: turns at once
    assert np.allclose(traces[0.1][:5], 0.0)  # 100 ms = 5 steps: the queued setpoints still hold the heading
    assert traces[0.1][5] > 0.0
    # The first setpoint sent was 0 + turn; it acts at step 6 exactly as it did at step 1 without the delay.
    assert traces[0.1][5] == pytest.approx(traces[0.0][0], abs=1e-6)


def test_chunk_rollout_rebuilds_the_yaw_queue():
    """A flown chunk with yaw_delay: queue per record, the acting setpoint in the residual data, ATS runs."""
    n = 5
    plant = acc_env(yaw_delay=0.1)
    learner = acc_env(yaw_delay=0.1, forward_residual=True, max_steps=10)
    model = MLP(feature_list=[21, 32, 32, 5])
    params = model.init(jax.random.PRNGKey(0), jnp.zeros(21))
    sim = rollout_real_world(plant, model, params, num_envs=1, num_steps=H, key=jax.random.PRNGKey(1),
                             wind=(0.0, 0.0, 0.0), time_scale=1.0)
    assert np.asarray(sim["psi_act0"]).shape == (H, 1)
    ro = sb.chunk_to_rollout(sim_to_chunk(sim), plant)
    q = np.asarray(ro["state_pre_seq"].quadrotor_state.psi_cmd_queue)
    assert q.shape == (H, 1, n)
    # Past the first n records the rebuilt queue matches what the plant had in flight.
    assert np.allclose(np.asarray(ro["psi_act0"])[n:], np.asarray(sim["psi_act0"])[n:], atol=1e-5)
    data = make_residual_dataset(ro, mass=1.0, dt=plant.dt)
    assert np.allclose(data[:, 13], np.asarray(ro["psi_act0"])[:, 0], atol=1e-6)
    residual, _ = train_residual_model(data, num_models=2, epochs=1, batch_size=8, **plant.residual_kwargs)
    cfg = SimpleNamespace(
        min_time_scale=0.25, time_scale_lr=0.4, time_scale_grad_clip=1.0, ats_safe_weight=3.0,
        ats_error_threshold=0.35, ats_barrier_sharpness=15.0, ats_horizon_steps=320, collect_steps=H,
        ats_rot_weight=0.05, policy_anchor_position_std=0.05, policy_anchor_velocity_std=0.1,
        policy_anchor_omega_std=0.05, policy_anchor_yaw_scale=0.05, policy_anchor_pitch_roll_scale=0.05,
    )
    alpha, _ = update_time_scale_with_ats(learner, model, params, residual, ro, 1.0, cfg)
    assert np.isfinite(alpha) and 0.25 <= alpha <= 1.0
    anchored = _sample_anchored_train_state(ro, learner, num_envs=8, key=jax.random.PRNGKey(2), cfg=cfg)
    assert anchored.env_state.quadrotor_state.psi_cmd_queue.shape == (8, n)
