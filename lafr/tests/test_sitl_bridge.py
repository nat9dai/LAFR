"""Learner side of the SITL file exchange: chunk -> rollout dict, waiting, dt filter."""
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from lafr import LAFR_PATH
from lafr.modules import MLP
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


@pytest.fixture(scope="module")
def setup():
    cfg = yaml.safe_load(open(f"{LAFR_PATH}/cfg/online_charpi.yaml"))
    plant = make_raw_env(cfg, high_fidelity=False, forward_residual=False, from_start=True, max_steps=H + 1)
    learner = make_raw_env(cfg, high_fidelity=False, forward_residual=True, from_start=False, max_steps=10)
    model = MLP(feature_list=[26, 32, 32, 4])
    params = model.init(jax.random.PRNGKey(0), jnp.zeros(26))
    sim = rollout_real_world(plant, model, params, num_envs=1, num_steps=H, key=jax.random.PRNGKey(1),
                             wind=(0.0, 0.0, 0.0), time_scale=1.0)
    return plant, learner, model, params, sim


def sim_to_chunk(sim, version=0, alpha=1.0):
    """Lay a simulated rollout out as the K = H + 1 records the flight node writes."""
    qs = sim["state_pre_seq"].quadrotor_state
    first = lambda x: np.asarray(x)[:, 0]
    pad = np.zeros((1, 4))
    return {
        "stamp": 0.02 * np.arange(H + 1),
        "phase_t": np.concatenate([first(sim["time0"]), first(sim["time1"])[-1:]]),
        "p": np.concatenate([first(sim["p0"]), first(sim["p1"])[-1:]]),
        "R": np.concatenate([first(sim["R0"]), first(sim["R1"])[-1:]]),
        "v": np.concatenate([first(sim["v0"]), first(sim["v1"])[-1:]]),
        "omega": np.concatenate([np.asarray(qs.omega)[:1, 0], first(sim["omega1"])]),
        "last_actions": np.concatenate([first(sim["last_actions0"]),
                                        np.asarray(sim["final_state"].last_actions)[:1]]),
        "command": np.concatenate([first(sim["command_action"]), pad]),
        "applied": np.concatenate([first(sim["applied_action"]), pad]),
        "version": np.asarray(version),
        "alpha": np.asarray(alpha),
    }


def test_chunk_to_rollout_matches_sim(setup):
    plant, _, _, _, sim = setup
    ro = sb.chunk_to_rollout(sim_to_chunk(sim), plant)
    for key in ("p0", "R0", "v0", "p1", "R1", "v1", "applied_action", "command_action", "time0", "time1",
                "last_actions0"):
        assert np.asarray(ro[key]).shape == np.asarray(sim[key]).shape, key
        assert np.allclose(ro[key], sim[key], atol=1e-5), key
    assert ro["state_pre_seq"].quadrotor_state.p.shape == (H, 1, 3)
    assert np.allclose(ro["state_pre_seq"].quadrotor_state.p, sim["state_pre_seq"].quadrotor_state.p, atol=1e-5)
    assert np.allclose(ro["state_pre_seq"].last_actions, sim["state_pre_seq"].last_actions, atol=1e-5)
    assert ro["dt_mask"].shape == (H,) and ro["dt_mask"].all()
    assert float(ro["time_scale"]) == pytest.approx(1.0)


def test_rollout_feeds_ats_and_anchoring(setup):
    plant, learner, model, params, sim = setup
    ro = sb.chunk_to_rollout(sim_to_chunk(sim), plant)
    data = make_residual_dataset(ro, mass=float(plant.quadrotor._mass), dt=plant.dt)
    residual, _ = train_residual_model(data, num_models=2, epochs=1, batch_size=8)
    cfg = SimpleNamespace(
        min_time_scale=0.25, time_scale_lr=0.4, time_scale_grad_clip=1.0, ats_safe_weight=3.0,
        ats_error_threshold=0.35, ats_barrier_sharpness=15.0, ats_horizon_steps=320, collect_steps=H,
        ats_rot_weight=0.05, policy_anchor_position_std=0.05, policy_anchor_velocity_std=0.1,
        policy_anchor_omega_std=0.05, policy_anchor_yaw_scale=0.05, policy_anchor_pitch_roll_scale=0.05,
    )
    alpha, _ = update_time_scale_with_ats(learner, model, params, residual, ro, 1.0, cfg)
    assert np.isfinite(alpha) and 0.25 <= alpha <= 1.0
    anchored = _sample_anchored_train_state(ro, learner, num_envs=8, key=jax.random.PRNGKey(2), cfg=cfg)
    assert anchored.env_state.quadrotor_state.p.shape == (8, 3)


def test_residual_dataset_mask(setup):
    plant, _, _, _, sim = setup
    ro = sb.chunk_to_rollout(sim_to_chunk(sim), plant)
    mask = np.ones(H, bool)
    mask[3] = False
    full = make_residual_dataset(ro, mass=1.279, dt=0.02)
    kept = make_residual_dataset(ro, mass=1.279, dt=0.02, mask=mask)
    assert kept.shape == (H - 1, 32) and np.allclose(kept, np.delete(full, 3, axis=0))


def test_valid_dt_mask_drops_only_gaps_and_duplicates():
    s = np.array([0.0, 0.016, 0.040, 0.041, 0.101])
    assert sb.valid_dt_mask(s).tolist() == [True, True, False, False]


def test_residual_dataset_carries_measured_dt(setup):
    plant, _, _, _, sim = setup
    chunk = sim_to_chunk(sim)
    chunk["stamp"] = np.cumsum(np.r_[0.0, np.tile([0.016, 0.024], H // 2)])
    ro = sb.chunk_to_rollout(chunk, plant)
    assert np.allclose(ro["dt_seq"][:, 0], np.diff(chunk["stamp"]))
    data = make_residual_dataset(ro, mass=1.279, dt=0.02, mask=ro["dt_mask"])
    assert data.shape == (H, 32) and np.allclose(data[:, 31], np.diff(chunk["stamp"]))


def test_residual_loss_integrates_each_row_with_its_dt():
    from lafr.modules.residual_module import _loss
    from lafr.objects.quadrotor_dynamics import quadrotor_dyn_rk4

    g = jnp.array([0.0, 0.0, -9.81])
    rows = []
    for c, w, dt in ((12.0, [0.5, 0.0, 0.0], 0.016), (8.0, [0.0, 0.3, 0.1], 0.024)):
        p, R, v, w = jnp.zeros(3), jnp.eye(3), jnp.array([1.0, 0.0, 0.0]), jnp.array(w)
        _, R1, v1 = quadrotor_dyn_rk4(p, R, v, lambda p_, R_, v_: g + R_ @ jnp.array([0.0, 0.0, c]),
                                      lambda p_, R_, v_: w, dt)
        rows.append((p, R.reshape(9), v, jnp.array([c]), w, v1, R1.reshape(9), jnp.array([dt])))
    keys = ("p_k", "R_k", "v_k", "c_k", "omega_k", "v_kp1", "R_kp1_flat", "dt")
    raw = {k: jnp.stack([r[i] for r in rows]) for i, k in enumerate(keys)}
    zero = {"a_res": jnp.zeros((2, 3)), "omega_res": jnp.zeros((2, 3))}
    loss, _ = _loss(zero, raw, 0.02, {}, 0.0)
    assert float(loss) < 1e-10


def test_make_bundle_round_trip(setup, tmp_path):
    plant, _, model, params, _ = setup
    b = sb.make_bundle(3, params, plant, 0.8, [28.14, 24.12, 5.169])
    sf.save_bundle(tmp_path, b)
    b2 = sf.load_bundle(sf.latest_bundle_path(tmp_path))
    x = np.random.default_rng(0).uniform(-1, 1, 26).astype(np.float32)
    assert np.allclose(sf.mlp_forward(b2.weights, x), np.asarray(model.apply(params, x)), atol=1e-5)
    assert b2.version == 3 and b2.alpha == pytest.approx(0.8)
    assert np.allclose(b2.obs_low, plant.observation_space.low)
    assert np.allclose(b2.hover_action, plant.hovering_action)


def write_chunk(ex, seq, version, alpha=1.0, partial=False, marker=0.0):
    c = {k: np.zeros((3,) + s) for k, s in (("p", (3,)), ("R", (3, 3)), ("v", (3,)), ("omega", (3,)),
                                             ("last_actions", (2, 4)), ("command", (4,)), ("applied", (4,)))}
    c["R"][:] = np.eye(3)
    c["p"][:, 0] = marker
    c.update(stamp=0.02 * np.arange(3), phase_t=0.02 * np.arange(3), version=np.asarray(version),
             alpha=np.asarray(alpha))
    np.savez(ex / f"chunk_{seq:05d}{'_partial' if partial else ''}.npz", **c)


def test_wait_returns_none_on_abort(setup, tmp_path):
    plant = setup[0]
    (tmp_path / "abort_00000.json").write_text(json.dumps({"version": 3, "alpha": 1.0, "reason": "x"}))
    assert sb.wait_for_sitl_rollout(tmp_path, plant, 3, 1.0, poll_s=0.01) is None


def test_wait_skips_chunks_with_bad_timing(setup, tmp_path):
    plant = setup[0]
    write_chunk(tmp_path, 0, version=3, marker=1.0)
    write_chunk(tmp_path, 1, version=3, marker=2.0)
    bad = dict(np.load(tmp_path / "chunk_00001.npz"))
    bad["stamp"] = 0.2 * np.arange(3)
    np.savez(tmp_path / "chunk_00001.npz", **bad)
    ro = sb.wait_for_sitl_rollout(tmp_path, plant, 3, 1.0, poll_s=0.01)
    assert ro["p0"][0, 0, 0] == 1.0


def test_wait_picks_newest_complete_matching_chunk(setup, tmp_path):
    plant = setup[0]
    write_chunk(tmp_path, 0, version=2, marker=2.0)
    write_chunk(tmp_path, 1, version=3, partial=True, marker=-1.0)
    write_chunk(tmp_path, 2, version=3, alpha=0.9, marker=-2.0)
    write_chunk(tmp_path, 3, version=3, marker=3.0)
    write_chunk(tmp_path, 4, version=3, marker=4.0)
    ro = sb.wait_for_sitl_rollout(tmp_path, plant, 3, 1.0, poll_s=0.01)
    assert ro["p0"][0, 0, 0] == 4.0
