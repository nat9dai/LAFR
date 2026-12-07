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


class FakeFlyer(threading.Thread):
    """Flies the newest bundle in the nominal model and records chunks like lafr_node does."""

    def __init__(self, ex, abort_versions=()):
        super().__init__(daemon=True)
        cfg = yaml.safe_load(open(CFG))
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
            if b.version in self.abort_versions or per_version.get(b.version, 0) >= 3 * (b.chunk_steps + 1):
                time.sleep(0.05)  # enough data for this version; wait for the next bundle
                continue
            qs = state.quadrotor_state
            last = np.asarray(state.last_actions)
            a = sf.policy_action(b, np.asarray(qs.p), np.asarray(qs.R), np.asarray(qs.v), last, phase)
            state = step(state, a)
            rec.append(stamp=0.02 * k, phase_t=phase, p=np.asarray(qs.p), R=np.asarray(qs.R), v=np.asarray(qs.v),
                       omega=np.asarray(qs.omega), last_actions=last, command=a,
                       applied=np.asarray(state.last_actions)[0], version=b.version, alpha=b.alpha)
            per_version[b.version] = per_version.get(b.version, 0) + 1
            phase, k = phase + 0.02, k + 1


def run_pipeline(monkeypatch, tmp_path, *extra):
    from lafr.online_learning import run_pipeline as rp

    argv = ["run_pipeline", "--cfg", CFG, "--plant", "sitl", "--exchange-dir", str(tmp_path / "ex"),
            "--output-dir", str(tmp_path / "out"), "--no-record-rerun", "--fresh-policy", "--no-jit-warmup",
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


def test_sitl_pipeline_smoke(monkeypatch, tmp_path, flyer):
    flyer()
    run_dir = run_pipeline(monkeypatch, tmp_path)
    ex = tmp_path / "ex"
    assert (ex / "policy_v000.npz").exists() and (ex / "policy_v001.npz").exists()
    assert len((run_dir / "metrics.csv").read_text().strip().splitlines()) == 1 + 2  # header + v0 + final v1
    assert np.load(run_dir / "dataset_v000.npy").shape == (32, 32)


def test_sitl_pipeline_rollback(monkeypatch, tmp_path, flyer):
    flyer(abort_versions={1})
    run_dir = run_pipeline(monkeypatch, tmp_path, "--iterations", "2")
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


def test_sitl_pipeline_writes_final_residual(monkeypatch, tmp_path, flyer):
    flyer()
    run_dir = run_pipeline(monkeypatch, tmp_path)
    assert (run_dir / "residuals" / "final").exists()
