"""Fit one residual model on every chunk flown in a SITL run (complete and partial).

    python -m lafr.online_learning.fit_residual <exchange_dir> [--cfg lafr/cfg/online_charpi.yaml]
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import orbax.checkpoint as ocp

from lafr.envs.state_traj_tracking_env import StateTrajTrackingEnv
from lafr.online_learning._paths import CFG_ROOT
from lafr.online_learning.cli import load_yaml
from lafr.online_learning.env_setup import make_raw_env
from lafr.online_learning.io import device_tree_to_host
from lafr.online_learning.pipeline import make_residual_dataset, train_residual_model
from lafr.online_learning.sitl_bridge import chunk_to_rollout


def fit_residual(exchange_dir, out_dir, raw_env: StateTrajTrackingEnv, *, epochs: int, num_models: int,
                 batch_size: int, spectral_lambda: float) -> tuple[Path, int]:
    """Train the residual on all transitions with a valid PX4 dt; save to <out_dir>/residuals/final.

    `epochs` counts full passes over the data (the residual trainer's epoch is one batch).

    Returns the checkpoint path and the number of transitions used.
    """
    datasets = []
    for path in sorted(Path(exchange_dir).glob("chunk_*.npz")):
        with np.load(path) as z:
            ro = chunk_to_rollout(dict(z), raw_env)
        if not ro["dt_mask"].any():
            continue
        datasets.append(make_residual_dataset(ro, mass=float(raw_env.quadrotor._mass), dt=float(raw_env.dt),
                                              mask=ro["dt_mask"]))
    if not datasets:
        raise SystemExit(f"no valid transitions in {exchange_dir}")
    dataset = np.concatenate(datasets)
    steps = epochs * math.ceil(len(dataset) / batch_size)
    params, _ = train_residual_model(dataset, num_models=num_models, epochs=steps, batch_size=batch_size,
                                     dt=float(raw_env.dt), spectral_lambda=spectral_lambda,
                                     **raw_env.residual_kwargs)
    ckpt = Path(out_dir) / "residuals" / "final"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ocp.PyTreeCheckpointer().save(os.path.abspath(ckpt), device_tree_to_host(params), force=True)
    return ckpt, len(dataset)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("exchange_dir")
    ap.add_argument("--cfg", default=str(CFG_ROOT / "online_charpi.yaml"))
    ap.add_argument("--out", default=None, help="default: the exchange dir")
    ap.add_argument("--epochs", type=int, default=None,
                    help="passes over the data; default: residual_final_epochs in the cfg")
    args = ap.parse_args()
    cfg = load_yaml(Path(args.cfg))
    env = make_raw_env(cfg, high_fidelity=False, forward_residual=False, from_start=True, max_steps=10)
    path, rows = fit_residual(
        args.exchange_dir, args.out or args.exchange_dir, env,
        epochs=args.epochs or int(cfg.get("residual_final_epochs", 50)),
        num_models=int(cfg.get("residual_models", 10)), batch_size=int(cfg.get("residual_batch_size", 128)),
        spectral_lambda=float(cfg.get("residual_spectral_lambda", 1.0e-4)),
    )
    print(f"final residual: {path} ({rows} transitions)")


if __name__ == "__main__":
    main()
