"""NumPy flight contract shared by the learner and the ROS flight node."""
import json
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lafr.objects import TrajColumns
from lafr.online_learning import sitl_flight as sf
from lafr.tests.test_charpi import make_charpi_env

C = [28.14, 24.12, 5.169]


def flax_weights(params, n):
    p = params["params"]
    return [(np.asarray(p[f"Dense_{i}"]["kernel"]), np.asarray(p[f"Dense_{i}"]["bias"])) for i in range(n)]


def test_obs_parity_with_env():
    from lafr.envs.wrappers import MinMaxObservationWrapper
    from lafr.online_learning.env_setup import make_ref_args

    env = make_charpi_env()
    state, _ = env.reset(jax.random.PRNGKey(3))
    alpha, t = 0.8, 1.37
    ref_traj, scale = make_ref_args(env, alpha)
    last = jnp.array([[12.0, 0.1, -0.2, 0.3], [13.0, -0.1, 0.2, 0.0]])
    st = state.replace(time=jnp.float32(t), init_ref_traj_idx=jnp.int32(0), last_actions=last)
    _, obs_env = MinMaxObservationWrapper(env).reset(None, st, (ref_traj, scale))

    ref = np.asarray(ref_traj)
    k = sf.ref_index(t, alpha, env.T_raw, env.dt, ref.shape[0])
    qs = st.quadrotor_state
    obs = sf.build_obs(np.asarray(qs.p), np.asarray(qs.R), np.asarray(qs.v), np.asarray(last),
                       ref[k, TrajColumns.POS.slice], ref[k, TrajColumns.VEL.slice])
    obs = sf.normalize_obs(obs, np.asarray(env.observation_space.low), np.asarray(env.observation_space.high))
    assert obs.shape == (26,)
    assert np.allclose(obs, np.asarray(obs_env), atol=1e-5)


def test_mlp_parity_with_flax():
    from lafr.modules import MLP

    model = MLP(feature_list=[26, 16, 16, 4])
    params = model.init(jax.random.PRNGKey(0), jnp.zeros(26))
    x = np.random.default_rng(0).normal(size=26).astype(np.float32)
    assert np.allclose(sf.mlp_forward(flax_weights(params, 3), x), np.asarray(model.apply(params, x)), atol=1e-5)


def test_thrust_round_trip():
    for eta in np.linspace(0.15, 0.80, 14):
        assert sf.thrust_to_throttle(sf.throttle_to_thrust(eta, C), C) == pytest.approx(eta, abs=1e-6)
    assert sf.thrust_to_throttle(1.279 * 9.81, C) == pytest.approx(0.239, abs=2e-3)
    assert sf.thrust_to_throttle(1e3, C) == 0.80
    assert sf.thrust_to_throttle(0.0, C) == 0.15


def test_remap_phase_matches_env():
    from lafr.online_learning.env_setup import remap_state_reference_phase

    env = make_charpi_env()
    state, _ = env.reset(jax.random.PRNGKey(0))
    st = state.replace(time=jnp.float32(12.3), init_ref_traj_idx=jnp.int32(0))
    out = remap_state_reference_phase(env, st, previous_time_scale=1.0, next_time_scale=0.7)
    assert sf.remap_phase(12.3, 1.0, 0.7, env.T_raw) == pytest.approx(float(out.time), abs=1e-4)


def stub_bundle(version):
    w = [(np.zeros((26, 4), np.float32), np.zeros(4, np.float32))]
    return sf.PolicyBundle(
        version=version, weights=w, obs_low=-np.ones(26), obs_high=np.ones(26),
        act_low=np.array([9.42, -6, -6, -6.0]), act_high=np.array([42.47, 6, 6, 6.0]),
        ref_pos=np.zeros((10, 3)), ref_vel=np.zeros((10, 3)), alpha=0.9, t_raw=100.0, dt=0.02,
        num_last_actions=2, chunk_steps=250, thrust_curve=np.array(C), hover_action=np.array([12.547, 0, 0, 0.0]),
    )


def test_bundle_atomic_and_round_trip(tmp_path):
    sf.save_bundle(tmp_path, stub_bundle(1))
    (tmp_path / "policy_v002.npz.tmp").write_bytes(b"junk")
    path = sf.latest_bundle_path(tmp_path)
    assert path.name == "policy_v001.npz"
    b = sf.load_bundle(path)
    assert b.version == 1 and b.alpha == pytest.approx(0.9) and b.num_last_actions == 2 and b.chunk_steps == 250
    assert np.allclose(b.hover_action, [12.547, 0, 0, 0])
    assert len(b.weights) == 1 and b.weights[0][0].shape == (26, 4)
    assert sf.latest_bundle_path(tmp_path / "missing") is None


def test_policy_action_clips_to_bounds():
    b = stub_bundle(0)
    b.weights[0][1][:] = [1e3, -1e3, 0.0, 0.0]
    a = sf.policy_action(b, np.zeros(3), np.eye(3), np.zeros(3), np.zeros((2, 4)), 0.0)
    assert np.allclose(a, [42.47, -6.0, 0.0, 0.0])


def rec(k, version=0, alpha=1.0):
    return dict(stamp=0.02 * k, phase_t=0.02 * k, p=np.full(3, float(k)), R=np.eye(3), v=np.zeros(3),
                omega=np.zeros(3), last_actions=np.zeros((2, 4)), command=np.zeros(4), applied=np.zeros(4),
                version=version, alpha=alpha)


def test_recorder_chunks_partials_and_abort(tmp_path):
    r = sf.FlightRecorder(tmp_path, chunk_steps=4)
    for k in range(9):
        r.append(**rec(k))
    c0, c1 = np.load(tmp_path / "chunk_00000.npz"), np.load(tmp_path / "chunk_00001.npz")
    assert c0["p"].shape == (5, 3) and c1["p"].shape == (5, 3)
    assert c0["p"][-1, 0] == c1["p"][0, 0] == 4.0
    assert int(c1["version"]) == 0 and float(c1["alpha"]) == 1.0

    for k in (9, 10):  # version switch: the lone v0 record is dropped, v1 starts fresh
        r.append(**rec(k, version=1))
    r.close("disengage")
    part = np.load(tmp_path / "chunk_00002_partial.npz")
    assert part["p"][:, 0].tolist() == [9.0, 10.0] and int(part["version"]) == 1

    for k in (11, 12):
        r.append(**rec(k, version=1, alpha=0.8))
    r.abort("tracking error 1.2 m", version=1, alpha=0.8)
    assert (tmp_path / "chunk_00003_partial.npz").exists()
    info = json.loads((tmp_path / "abort_00003.json").read_text())
    assert info == {"version": 1, "alpha": 0.8, "reason": "tracking error 1.2 m"}
    assert not list(tmp_path.glob("*.tmp"))


def test_abort_reason():
    hover = np.array([12.5, 0.0, 0.0, 0.0])
    c = np.array([0.0, 0.0, 1.2])
    assert sf.abort_reason(c, c, np.array([np.nan, 0, 0, 0])) is not None
    assert sf.abort_reason(np.array([2.6, 0, 1.2]), np.array([2.4, 0, 1.2]), hover) is not None
    assert sf.abort_reason(np.array([0, 0, 0.2]), np.array([0, 0, 0.3]), hover) is not None
    assert sf.abort_reason(c, np.array([1.1, 0, 1.2]), hover) is not None
    assert sf.abort_reason(np.array([1.9, 0, 1.2]), np.array([1.8, 0, 1.2]), hover) is None


def test_loads_in_system_python_without_lafr():
    code = (
        "import importlib.util, sys\n"
        "s = importlib.util.spec_from_file_location('sitl_flight', sys.argv[1])\n"
        "m = importlib.util.module_from_spec(s); sys.modules['sitl_flight'] = m; s.loader.exec_module(m)\n"
        "assert 'jax' not in sys.modules and 'lafr' not in sys.modules\n"
        "print(round(m.thrust_to_throttle(12.547, [28.14, 24.12, 5.169]), 3))\n"
    )
    out = subprocess.run(["/usr/bin/python3", "-c", code, sf.__file__], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "0.239"


def test_act_schedule_averages_period_on_8ms_grid():
    next_us, acted = None, []
    for stamp in range(0, 400_000, 8000):  # SITL EKF odometry every 8 ms
        due, next_us = sf.act_due(stamp, next_us, 20_000)
        if due:
            acted.append(stamp)
    steps = np.diff(acted)
    assert set(steps.tolist()) <= {16_000, 24_000}
    assert abs(steps.mean() - 20_000) < 500


def test_act_schedule_resyncs_after_a_gap():
    due, nxt = sf.act_due(0, None, 20_000)
    due, nxt = sf.act_due(500_000, nxt, 20_000)
    assert due and nxt == 520_000


def test_clip_action_keeps_non_finite_so_abort_fires():
    b = stub_bundle(0)
    raw = np.array([np.inf, -np.inf, 0.0, 0.0])
    a = sf.clip_action(b, raw)
    assert not np.all(np.isfinite(a))
    assert sf.abort_reason(np.zeros(3) + [0, 0, 1.2], np.array([0, 0, 1.2]), a) is not None
    assert np.allclose(sf.clip_action(b, np.array([99.0, -9.0, 0.5, 0.0])), [42.47, -6.0, 0.5, 0.0])


def test_flight_data_present(tmp_path):
    assert not sf.flight_data_present(tmp_path / "missing")
    (tmp_path / "policy_v000.npz").write_bytes(b"")
    assert not sf.flight_data_present(tmp_path)
    (tmp_path / "chunk_00000_partial.npz").write_bytes(b"")
    assert sf.flight_data_present(tmp_path)


def rot(axis, deg):
    from scipy.spatial.transform import Rotation as Rot

    return Rot.from_rotvec(np.radians(deg) * np.asarray(axis, float)).as_matrix()


def test_level_command_is_hover_when_level_and_still():
    a = sf.level_command(np.eye(3), np.zeros(3), hover_thrust=12.547)
    assert np.allclose(a, [12.547, 0.0, 0.0, 0.0], atol=1e-9)


def test_level_command_rotates_back_toward_level():
    for axis, deg in (([0, 1, 0], 30), ([1, 0, 0], -45), ([1, 1, 0], 60)):
        R = rot(axis, deg)
        a = sf.level_command(R, np.zeros(3), hover_thrust=12.547)
        w = a[1:]
        assert a[3] == 0.0 and np.all(np.abs(w) <= 6.0)
        R_next = R @ rot(w / np.linalg.norm(w), np.degrees(np.linalg.norm(w) * 0.02))
        assert R_next[2, 2] > R[2, 2]  # body z moved toward world up
        assert a[0] > 12.547  # tilted: more thrust to hold altitude


def test_level_command_brakes_a_fall():
    assert sf.level_command(np.eye(3), np.array([0, 0, -1.0]), hover_thrust=12.547)[0] > 12.547
    assert sf.level_command(np.eye(3), np.array([0, 0, 1.0]), hover_thrust=12.547)[0] < 12.547


def test_soft_start_rate_ramps_smoothly_to_full_speed():
    assert sf.soft_start_rate(0.0, 2.0) == 0.0
    assert sf.soft_start_rate(1.0, 2.0) == pytest.approx(0.5)
    assert sf.soft_start_rate(2.0, 2.0) == 1.0 and sf.soft_start_rate(9.0, 2.0) == 1.0
    r = [sf.soft_start_rate(t, 2.0) for t in np.linspace(0, 2, 41)]
    assert all(b >= a for a, b in zip(r, r[1:]))
    assert sf.soft_start_rate(0.3, 0.0) == 1.0  # ramp off
