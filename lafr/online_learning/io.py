"""Filesystem I/O for the online-learning pipeline.

JAX-tree synchronization, Orbax checkpoint reads/writes, CSV/numpy artifact
writes, and matplotlib plots. No algorithm logic — every function here is
either a sync-point or a pure persistence helper.
"""
from __future__ import annotations

import csv
import glob
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from lafr.online_learning._paths import PROJECT_ROOT


def block_until_ready_tree(tree: Any) -> Any:
    """Synchronize all JAX leaves so stage timings do not bleed into each other."""
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    jax.effects_barrier()
    return tree


def device_tree_to_host(tree: Any) -> Any:
    """Copy checkpoint payloads to host memory before Orbax starts file I/O."""

    def convert(leaf):
        if isinstance(leaf, (jax.Array, np.ndarray)):
            return np.asarray(jax.device_get(leaf))
        return leaf

    return jax.tree_util.tree_map(convert, block_until_ready_tree(tree))


def tree_to_float32(tree: Any) -> Any:
    def convert(x):
        if hasattr(x, "dtype") and np.issubdtype(np.asarray(x).dtype, np.floating):
            return jnp.asarray(x, dtype=jnp.float32)
        return x

    return jax.tree_util.tree_map(convert, tree)


def make_run_dir(base_output_dir: str) -> Path:
    base = Path(base_output_dir)
    base.mkdir(parents=True, exist_ok=True)
    existing = sorted(base.glob("v[0-9]*_*"))
    max_version = 0
    for path in existing:
        try:
            max_version = max(max_version, int(path.name.split("_", 1)[0][1:]))
        except (IndexError, ValueError):
            continue
    run_dir = base / f"v{max_version + 1}_{datetime.now().strftime('%m%d_%H%M')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def find_default_policy_dir() -> str | None:
    patterns = [
        PROJECT_ROOT / "outputs" / "tracking" / "v*" / "policy_params",
    ]
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(glob.glob(str(pattern)))
    if not matches:
        return None
    matches.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return str(Path(matches[0]).parent)


def resolve_policy_checkpoint(base_policy_dir: str | None) -> Path | None:
    if base_policy_dir is None:
        base_policy_dir = find_default_policy_dir()
    if base_policy_dir is None:
        raise FileNotFoundError(
            "No base tracking policy found. Run "
            "Re-run without `--skip-base-training` (the default), or pass "
            "`--base-policy-dir`."
        )
    path = Path(base_policy_dir).expanduser()
    if path.name in {"policy_params", "best_policy_params"}:
        return path
    for name in ("policy_params", "best_policy_params"):
        candidate = path / name
        if candidate.exists():
            return candidate
    return path


def save_policy(
    run_dir: Path,
    version: int,
    params: Any,
    feature_list: list[int],
    time_scale: float,
) -> Path:
    ckpt_dir = run_dir / "policies" / f"version_{version:03d}" / "policy_params"
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    ocp.PyTreeCheckpointer().save(
        os.path.abspath(ckpt_dir),
        device_tree_to_host({
            "params": params,
            "feature_list": np.array(feature_list),
            "task": np.array(list("tracking".encode())),
            "time_scale": np.asarray(time_scale, dtype=np.float32),
        }),
        force=True,
    )
    return ckpt_dir


def save_residual(run_dir: Path, version: int, residual_params: dict[str, Any]) -> Path:
    ckpt_dir = run_dir / "residuals" / f"version_{version:03d}"
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    ocp.PyTreeCheckpointer().save(os.path.abspath(ckpt_dir), device_tree_to_host(residual_params), force=True)
    return ckpt_dir


def append_metrics(path: Path, row: dict[str, Any]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def plot_metric(rows: list[dict[str, Any]], y_key: str, ylabel: str, save_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [int(row["policy_version"]) for row in rows]
    ys = [float(row[y_key]) for row in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel("Policy version")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
