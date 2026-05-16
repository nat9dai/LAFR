#!/usr/bin/env python3
"""Bit-exact diff of two LAFR pipeline run directories.

Compares all numerical artifacts produced by `python -m lafr.online_learning.run_pipeline`
between a baseline run and a candidate run. Used to verify that structural
refactors do not change the JAX computation.

Files compared:
  - *.npy                                  : raw sha256
  - metrics.csv                            : sha256 of all rows minus timing columns
  - policies/v*/, residuals/v*/, policy_params/, best_policy_params/
                                           : recursive sha256 of every file in the dir
  - summary.csv, summary.json              : sha256 (minus timing fields in json)
  - ats_time_scale_v*.json                 : sha256 of payload minus timing fields

Files skipped:
  - *.png (matplotlib rendering not deterministic across hosts)
  - pipeline_config.json (contains output_dir string which differs per run)
  - source_config.yaml (config snapshot, no numerical impact)
  - online_learning.rrd (Rerun recording, when present)

Exits 0 if every comparable file PASSES, nonzero otherwise.

Usage:
    python tools/diff_run.py outputs/_baseline_online outputs/_check_online
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Iterable

# Columns in metrics.csv that depend on wall clock and must be excluded.
_METRICS_TIMING_COLS = {
    "collection_s",
    "residual_train_s",
    "ats_time_scale_s",
    "policy_train_s",
    "eval_s",
    "iteration_total_s",
    "ats_dispatch_s",
    "ats_wall_time_s",
}
# Fields in ats_time_scale_v*.json that depend on wall clock.
_ATS_TIMING_FIELDS = {"ats_dispatch_s", "wall_time_s"}
# Fields in summary.json that depend on wall clock / run-dir name.
_SUMMARY_VARIANT_FIELDS = {"version", "compile_time_s", "train_time_s", "total_time_s"}

# Files / globs we never compare.
_SKIP_GLOBS = {"*.png", "online_learning.rrd", "pipeline_config.json", "source_config.yaml"}

# Orbax metadata files that contain wall-clock timestamps and so cannot be
# byte-compared between runs; the *data* content is in `d/` blobs.
_ORBAX_TIMESTAMP_FILES = {"_CHECKPOINT_METADATA", "manifest.ocdbt"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_metrics_csv(path: Path) -> str:
    rows = []
    with path.open() as f:
        reader = csv.DictReader(f)
        cols = [c for c in (reader.fieldnames or []) if c not in _METRICS_TIMING_COLS]
        for row in reader:
            rows.append([row.get(c, "") for c in cols])
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(cols)
    writer.writerows(rows)
    return _sha256_bytes(buf.getvalue().encode())


def _hash_filtered_json(path: Path, drop_keys: set[str]) -> str:
    with path.open() as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in drop_keys:
            data.pop(key, None)
    return _sha256_bytes(json.dumps(data, sort_keys=True).encode())


def _hash_orbax_dir(root: Path) -> str:
    """Restore an Orbax checkpoint and hash the deserialized pytree.

    Orbax's on-disk layout is non-deterministic across saves (zstd compression
    layout drifts, manifest carries timestamps, data blobs are UUID-named).
    The actual tensor values *are* deterministic, so we restore and hash the
    underlying bytes of every leaf instead of comparing files directly.
    """
    import numpy as _np
    try:
        import orbax.checkpoint as ocp  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "tools/diff_run.py requires orbax-checkpoint for Orbax dir diffs. "
            "Install it (it ships with the lafr env) or skip Orbax-bearing runs."
        ) from exc

    restored = ocp.PyTreeCheckpointer().restore(os.path.abspath(root))

    leaves: list[tuple[str, str]] = []  # (path, sha)
    def walk(obj, path: str = ""):
        if isinstance(obj, dict):
            for k in sorted(obj.keys()):
                walk(obj[k], path + f"/{k}")
            return
        if isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                walk(v, path + f"/{i}")
            return
        arr = _np.asarray(obj)
        h = hashlib.sha256()
        h.update(str(arr.dtype).encode()); h.update(b"|")
        h.update(str(arr.shape).encode()); h.update(b"|")
        h.update(arr.tobytes())
        leaves.append((path, h.hexdigest()))

    walk(restored)
    leaves.sort()
    h = hashlib.sha256()
    for path, leaf_sha in leaves:
        h.update(path.encode()); h.update(b"\x00")
        h.update(leaf_sha.encode()); h.update(b"\x00")
    return h.hexdigest()


def _is_orbax_dir(path: Path) -> bool:
    return path.is_dir() and (path / "_CHECKPOINT_METADATA").exists()


def _enumerate_artifacts(run_dir: Path) -> Iterable[tuple[str, Path, str]]:
    """Yield (relative_key, path, kind) for every comparable artifact under run_dir.

    kind: "file_sha", "metrics_csv", "ats_json", "dir_sha".
    """
    # Pass 1: find every Orbax checkpoint dir (anywhere under run_dir).
    orbax_dirs: list[Path] = []
    for path in sorted(run_dir.rglob("*")):
        if _is_orbax_dir(path):
            orbax_dirs.append(path)

    def inside_orbax(p: Path) -> bool:
        return any(p == odir or odir in p.parents for odir in orbax_dirs)

    for odir in orbax_dirs:
        yield (str(odir.relative_to(run_dir)), odir, "dir_sha")

    # Pass 2: leaf files not inside an Orbax dir.
    for path in sorted(run_dir.rglob("*")):
        if path.is_dir():
            continue
        if inside_orbax(path):
            continue
        if any(path.match(glob) for glob in _SKIP_GLOBS):
            continue
        rel = path.relative_to(run_dir)
        name = path.name
        if name == "metrics.csv":
            yield (str(rel), path, "metrics_csv")
        elif name.startswith("ats_time_scale_v") and name.endswith(".json"):
            yield (str(rel), path, "ats_json")
        elif name == "summary.json":
            yield (str(rel), path, "summary_json")
        elif path.suffix in {".npy", ".csv", ".json"}:
            yield (str(rel), path, "file_sha")


def _hash_artifact(path: Path, kind: str) -> str:
    if kind == "metrics_csv":
        return _hash_metrics_csv(path)
    if kind == "ats_json":
        return _hash_filtered_json(path, _ATS_TIMING_FIELDS)
    if kind == "summary_json":
        return _hash_filtered_json(path, _SUMMARY_VARIANT_FIELDS)
    if kind == "dir_sha":
        return _hash_orbax_dir(path)
    return _sha256_file(path)


def _resolve_run_dir(root: Path) -> Path:
    """If `root` contains a single v* run subdir, return it; else return root."""
    if not root.is_dir():
        raise FileNotFoundError(root)
    children = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("v"))
    if len(children) == 1:
        return children[0]
    return root


def diff(baseline: Path, candidate: Path) -> int:
    baseline = _resolve_run_dir(baseline)
    candidate = _resolve_run_dir(candidate)
    base_map = {key: (p, kind) for key, p, kind in _enumerate_artifacts(baseline)}
    cand_map = {key: (p, kind) for key, p, kind in _enumerate_artifacts(candidate)}
    keys = sorted(set(base_map) | set(cand_map))
    fails = 0
    for key in keys:
        b = base_map.get(key)
        c = cand_map.get(key)
        if b is None:
            print(f"FAIL  {key}  (missing in baseline)")
            fails += 1
            continue
        if c is None:
            print(f"FAIL  {key}  (missing in candidate)")
            fails += 1
            continue
        bh = _hash_artifact(b[0], b[1])
        ch = _hash_artifact(c[0], c[1])
        if bh == ch:
            print(f"PASS  {key}")
        else:
            print(f"FAIL  {key}  ({bh[:8]} vs {ch[:8]})")
            fails += 1
    total = len(keys)
    if fails:
        print(f"\n{fails}/{total} artifacts differ.")
    else:
        print(f"\n{total}/{total} artifacts match.")
    return fails


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    sys.exit(0 if diff(args.baseline, args.candidate) == 0 else 1)


if __name__ == "__main__":
    main()
