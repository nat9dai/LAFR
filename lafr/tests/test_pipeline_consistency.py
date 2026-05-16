"""End-to-end --smoke run; metrics + checkpoints must match a committed baseline.

Opt-in via the ``LAFR_BASELINE_DIR`` environment variable. The baseline itself
(10-100 MB of .npy + Orbax dirs) is not committed to the repo; the user (or CI)
captures it once, sets the env var, and every subsequent run of the test
verifies bit-exact reproduction.

Capture once::

    rm -rf outputs/_baseline_online outputs/_baseline_tracking
    JAX_PLATFORMS=cpu python -m lafr.online_learning.run_pipeline \\
        --smoke --seed 42 --no-record-rerun \\
        --output-dir outputs/_baseline_online \\
        --base-log-dir outputs/_baseline_tracking

Then run the test::

    LAFR_BASELINE_DIR=outputs JAX_PLATFORMS=cpu pytest -q lafr/tests/test_pipeline_consistency.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from lafr import LAFR_PATH

PROJECT_ROOT = Path(LAFR_PATH).parent
DIFF_TOOL = PROJECT_ROOT / "tools" / "diff_run.py"


def _baseline_root() -> Path | None:
    value = os.environ.get("LAFR_BASELINE_DIR")
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@pytest.mark.skipif(
    _baseline_root() is None,
    reason="LAFR_BASELINE_DIR not set; skipping numerical-consistency check.",
)
def test_smoke_pipeline_matches_baseline(tmp_path: Path) -> None:
    baseline = _baseline_root()
    assert baseline is not None  # narrow Optional for the type checker
    baseline_online = baseline / "_baseline_online"
    baseline_tracking = baseline / "_baseline_tracking"
    if not baseline_online.exists() or not baseline_tracking.exists():
        pytest.skip(
            f"Baseline run dirs not found under {baseline}; run the capture "
            "command from the test docstring first."
        )

    check_online = tmp_path / "online"
    check_tracking = tmp_path / "tracking"
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lafr.online_learning.run_pipeline",
            "--smoke",
            "--seed",
            "42",
            "--no-record-rerun",
            "--output-dir",
            str(check_online),
            "--base-log-dir",
            str(check_tracking),
        ],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
    )

    for label, base, cand in (
        ("online", baseline_online, check_online),
        ("tracking", baseline_tracking, check_tracking),
    ):
        result = subprocess.run(
            [sys.executable, str(DIFF_TOOL), str(base), str(cand)],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"{label} diff failed:\n{result.stdout}\n{result.stderr}"
        )
