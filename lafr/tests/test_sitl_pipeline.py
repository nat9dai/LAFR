"""run_pipeline --plant sitl against a fake flight node that flies bundles in the nominal model."""
import json
import sys
import threading
import time

import jax
import numpy as np
import pytest
import yaml

from lafr import LAFR_PATH
from lafr.online_learning import sitl_flight as sf
from lafr.online_learning.env_setup import make_raw_env

CFG = f"{LAFR_PATH}/cfg/online_charpi.yaml"
ACC_CFG = f"{LAFR_PATH}/cfg/online_charpi_acc.yaml"


class FakeFlyer(threading.Thread):
    """Flies the newest bundle in the nominal model and records chunks like lafr_node does."""

    def __init__(self, ex, abort_versions=(), abort_when=None, cfg=CFG):
        super().__init__(daemon=True)
        self.abort_when = dict(abort_when or {})  # version -> callable; abort once it returns True
        cfg = yaml.safe_load(open(cfg))
        self.env = make_raw_env(cfg, high_fidelity=False, forward_residual=False, from_start=True, max_steps=10)
        self.ex, self.abort_versions, self.stop = ex, set(abort_versions), threading.Event()

    def run(self):
        step = jax.jit(lambda s, a: self.env.step_dynamics_only(s, a, None))
        state, _ = self.env.reset(jax.random.PRNGKey(0))
        rec, b, phase, k, per_version = None, None, 0.0, 0, {}
        while not self.stop.is_set():
            path = sf.latest_bundle_path(self.ex)
            if path is None:
                time.sleep(0.05)
                continue
            if b is None or path.name != f"policy_v{b.version:03d}.npz":
                new = sf.load_bundle(path)
                if b is not None and new.alpha != b.alpha:
                    phase = sf.remap_phase(phase, b.alpha, new.alpha, new.t_raw)
                b = new
                rec = rec or sf.FlightRecorder(self.ex, b.chunk_steps)
                if b.version in self.abort_versions:
                    rec.abort("fake abort", b.version, b.alpha)
                    continue
            when = self.abort_when.get(b.version)
            if when is not None and when():
                rec.abort("fake abort while training", b.version, b.alpha)
                self.abort_versions.add(b.version)
                del self.abort_when[b.version]
                continue
            if b.version in self.abort_versions or per_version.get(b.version, 0) >= 3 * (b.chunk_steps + 1):
                time.sleep(0.05)  # enough data for this version; wait for the next bundle
                continue
            qs = state.quadrotor_state
            last = np.asarray(state.last_actions)
            acc = hasattr(qs, "psi")  # acc level: heading-only attitude, record the lagged acceleration
            c, s = (np.cos(qs.psi), np.sin(qs.psi)) if acc else (1.0, 0.0)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) if acc else np.asarray(qs.R)
            a = sf.policy_action(b, np.asarray(qs.p), R, np.asarray(qs.v), last, phase)
            state = step(state, a)
            rec.append(stamp=0.02 * k, phase_t=phase, p=np.asarray(qs.p), R=R, v=np.asarray(qs.v),
                       omega=np.zeros(3) if acc else np.asarray(qs.omega), last_actions=last, command=a,
                       applied=np.asarray(state.last_actions)[0], version=b.version, alpha=b.alpha,
                       **({"a": np.asarray(qs.a)} if acc else {}))
            per_version[b.version] = per_version.get(b.version, 0) + 1
            phase, k = phase + 0.02, k + 1


@pytest.fixture(scope="session")
def base_ckpt(tmp_path_factory):
    import argparse

    from lafr.scripts.train import train_base_policy

    run = train_base_policy(argparse.Namespace(
        task="tracking", log_dir=str(tmp_path_factory.mktemp("base")), cfg=f"{LAFR_PATH}/cfg/base_charpi.yaml",
        seed=0, num_envs=8, num_epochs=2, lr=None, no_rerun=True))
    return str(run / "policy_params")


@pytest.fixture(scope="session")
def acc_base_ckpt(tmp_path_factory):
    import argparse

    from lafr.scripts.train import train_base_policy

    run = train_base_policy(argparse.Namespace(
        task="tracking", log_dir=str(tmp_path_factory.mktemp("acc_base")), cfg=f"{LAFR_PATH}/cfg/base_charpi_acc.yaml",
        seed=0, num_envs=8, num_epochs=2, lr=None, no_rerun=True, yaw_target="centre"))
    return str(run / "policy_params")


def run_pipeline(monkeypatch, tmp_path, *extra, base=None, cfg=CFG):
    from lafr.online_learning import run_pipeline as rp

    policy = ["--base-policy-dir", base, "--skip-base-training"] if base else []
    argv = ["run_pipeline", "--cfg", cfg, "--plant", "sitl", "--exchange-dir", str(tmp_path / "ex"),
            "--output-dir", str(tmp_path / "out"), "--no-record-rerun", *policy, "--no-jit-warmup",
            "--iterations", "1", "--collect-steps", "32", "--policy-envs", "2", "--policy-epochs", "1",
            "--residual-epochs", "1", "--residual-batch-size", "16", "--residual-models", "2",
            "--residual-final-epochs", "2", "--no-show-bptt-progress", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    rp.main()
    return next((tmp_path / "out").iterdir())


@pytest.fixture
def flyer(tmp_path):
    flyers = []

    def start(**kw):
        (tmp_path / "ex").mkdir(exist_ok=True)
        f = FakeFlyer(tmp_path / "ex", **kw)
        f.start()
        flyers.append(f)
        return f

    yield start
    for f in flyers:
        f.stop.set()


def test_sitl_pipeline_smoke(monkeypatch, tmp_path, flyer, base_ckpt):
    flyer()
    run_dir = run_pipeline(monkeypatch, tmp_path, base=base_ckpt)
    ex = tmp_path / "ex"
    assert (ex / "policy_v000.npz").exists() and (ex / "policy_v001.npz").exists()
    assert len((run_dir / "metrics.csv").read_text().strip().splitlines()) == 1 + 2  # header + v0 + final v1
    assert np.load(run_dir / "dataset_v000.npy").shape == (32, 32)


def test_sitl_pipeline_rollback(monkeypatch, tmp_path, flyer, base_ckpt):
    flyer(abort_versions={1})
    run_dir = run_pipeline(monkeypatch, tmp_path, "--iterations", "2", base=base_ckpt)
    rollbacks = [json.loads(line) for line in (run_dir / "rollbacks.jsonl").read_text().splitlines()]
    assert rollbacks[0]["aborted_version"] == 1 and rollbacks[0]["restored_version"] == 0
    v0, v2 = (sf.load_bundle(tmp_path / "ex" / f"policy_v00{i}.npz") for i in (0, 2))
    assert v2.alpha == pytest.approx(v0.alpha)
    assert all(np.allclose(a[0], b[0]) for a, b in zip(v0.weights, v2.weights))


def test_refuses_used_exchange_dir(monkeypatch, tmp_path):
    (tmp_path / "ex").mkdir()
    (tmp_path / "ex" / "policy_v000.npz").write_bytes(b"old run")
    with pytest.raises(SystemExit, match="ex"):
        run_pipeline(monkeypatch, tmp_path)


def test_fit_residual_all_chunks(tmp_path):
    from lafr.online_learning.fit_residual import fit_residual

    cfg = yaml.safe_load(open(CFG))
    env = make_raw_env(cfg, high_fidelity=False, forward_residual=False, from_start=True, max_steps=10)
    ex = tmp_path / "ex"
    ex.mkdir()
    rec = sf.FlightRecorder(ex, chunk_steps=8)
    rng = np.random.default_rng(0)
    for k in range(20):  # 2 complete chunks (8 transitions each) + a 3-record partial after the switch
        stamp = 0.02 * k + (0.02 if k == 5 else 0.0)  # gap + duplicate around record 5 drop 2 transitions
        rec.append(stamp=stamp, phase_t=0.02 * k, p=rng.normal(size=3), R=np.eye(3), v=rng.normal(size=3),
                   omega=np.zeros(3), last_actions=np.full((2, 4), 12.5), command=np.full(4, 12.5),
                   applied=np.array([12.5, 0, 0, 0]), version=0 if k < 17 else 1, alpha=1.0)
    rec.close()
    path, rows = fit_residual(ex, tmp_path / "out", env, epochs=2, num_models=2, batch_size=4, spectral_lambda=1e-4)
    assert path == tmp_path / "out" / "residuals" / "final" and path.exists()
    assert rows == 8 + 8 + 2 - 2


def test_sitl_pipeline_writes_final_residual(monkeypatch, tmp_path, flyer, base_ckpt):
    flyer()
    run_dir = run_pipeline(monkeypatch, tmp_path, base=base_ckpt)
    assert (run_dir / "residuals" / "final").exists()


def test_abort_while_training_rolls_back_instead_of_publishing(monkeypatch, tmp_path, flyer, base_ckpt):
    learner_has_v1_data = lambda: any((tmp_path / "out").glob("*/dataset_v001.npy"))
    flyer(abort_when={1: learner_has_v1_data})
    run_dir = run_pipeline(monkeypatch, tmp_path, "--iterations", "2", base=base_ckpt)
    rollbacks = [json.loads(line) for line in (run_dir / "rollbacks.jsonl").read_text().splitlines()]
    assert rollbacks[0]["aborted_version"] == 1 and rollbacks[0]["restored_version"] == 0
    v0, v2 = (sf.load_bundle(tmp_path / "ex" / f"policy_v00{i}.npz") for i in (0, 2))
    assert all(np.allclose(a[0], b[0]) for a, b in zip(v0.weights, v2.weights))


def test_repeated_aborts_fall_back_past_aborted_copies(monkeypatch, tmp_path, flyer, base_ckpt):
    flyer(abort_versions={2, 3})
    run_dir = run_pipeline(monkeypatch, tmp_path, "--iterations", "3", "--ats-error-threshold", "100",
                           base=base_ckpt)
    rollbacks = [json.loads(line) for line in (run_dir / "rollbacks.jsonl").read_text().splitlines()]
    assert [(r["aborted_version"], r["restored_version"]) for r in rollbacks] == [(2, 1), (3, 0)]


def test_wait_messages_visible_in_quiet_mode(monkeypatch, tmp_path, flyer, base_ckpt, capsys):
    from lafr.online_learning import run_pipeline as rp
    from lafr.online_learning.tui import CONSOLE

    real_wait = rp.wait_for_sitl_rollout

    def chatty_wait(*a, **kw):
        CONSOLE.print("probe: waiting for a chunk")
        return real_wait(*a, **kw)

    monkeypatch.setattr(rp, "wait_for_sitl_rollout", chatty_wait)
    flyer()
    run_pipeline(monkeypatch, tmp_path, "--quiet-terminal", base=base_ckpt)
    assert "probe: waiting for a chunk" in capsys.readouterr().out


def test_sitl_refuses_missing_base_policy(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="TYPO"):
        run_pipeline(monkeypatch, tmp_path, base=str(tmp_path / "TYPO" / "policy_params"))


def test_sitl_refuses_fresh_policy(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="fresh"):
        run_pipeline(monkeypatch, tmp_path, "--fresh-policy")


def test_final_fit_runs_full_passes_and_skips_empty_chunks(tmp_path, monkeypatch):
    from lafr.online_learning import fit_residual as fr

    cfg = yaml.safe_load(open(CFG))
    env = make_raw_env(cfg, high_fidelity=False, forward_residual=False, from_start=True, max_steps=10)
    ex = tmp_path / "ex"
    ex.mkdir()
    rec = sf.FlightRecorder(ex, chunk_steps=8)
    for k in range(9):
        rec.append(stamp=0.02 * k, phase_t=0.02 * k, p=np.full(3, 0.1 * k), R=np.eye(3), v=np.ones(3),
                   omega=np.zeros(3), last_actions=np.full((2, 4), 12.5), command=np.full(4, 12.5),
                   applied=np.array([12.5, 0, 0, 0]), version=0, alpha=1.0)
    for k, stamp in enumerate((1.0, 1.5)):  # a 2-record partial whose only step is a gap
        rec.append(stamp=stamp, phase_t=stamp, p=np.zeros(3), R=np.eye(3), v=np.zeros(3), omega=np.zeros(3),
                   last_actions=np.zeros((2, 4)), command=np.zeros(4), applied=np.zeros(4), version=1, alpha=1.0)
    rec.close()
    seen = {}

    def fake_train(dataset, *, num_models, epochs, batch_size, dt, spectral_lambda):
        seen.update(rows=len(dataset), steps=epochs)
        return {"model_params": {}, "norm_stats": {}}, 0.0

    monkeypatch.setattr(fr, "train_residual_model", fake_train)
    path, rows = fr.fit_residual(ex, tmp_path / "out", env, epochs=5, num_models=2, batch_size=3, spectral_lambda=0.0)
    assert rows == seen["rows"] == 8
    assert seen["steps"] == 5 * 3  # 5 passes over 8 rows in batches of 3


def test_base_policy_abort_republishes_base_and_continues(monkeypatch, tmp_path, flyer, base_ckpt):
    flyer(abort_versions={0})
    run_dir = run_pipeline(monkeypatch, tmp_path, base=base_ckpt)
    rollbacks = [json.loads(line) for line in (run_dir / "rollbacks.jsonl").read_text().splitlines()]
    assert [(r["aborted_version"], r["restored_version"]) for r in rollbacks] == [(0, 0)]
    v0, v1 = (sf.load_bundle(tmp_path / "ex" / f"policy_v00{i}.npz") for i in (0, 1))
    assert all(np.allclose(a[0], b[0]) for a, b in zip(v0.weights, v1.weights))
    assert (run_dir / "residuals" / "final").exists()


def test_acc_sitl_pipeline_smoke(monkeypatch, tmp_path, flyer, acc_base_ckpt):
    flyer(cfg=ACC_CFG)
    run_dir = run_pipeline(monkeypatch, tmp_path, "--yaw-target", "centre", base=acc_base_ckpt, cfg=ACC_CFG)
    ex = tmp_path / "ex"
    b = sf.load_bundle(ex / "policy_v001.npz")
    assert b.act_low.shape == (5,) and b.acc_lag is not None and np.allclose(b.yaw_point, [0, 0])
    assert np.load(run_dir / "dataset_v000.npy").shape == (32, 19)
    assert "yaw_err_mean_deg" in (run_dir / "metrics.csv").read_text().splitlines()[0]
    assert (run_dir / "residuals" / "final").exists()
