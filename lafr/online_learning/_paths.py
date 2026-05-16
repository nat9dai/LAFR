"""Shared filesystem anchors for the online-learning sub-package.

Living in its own module so both the CLI/config side (`cli.py`) and the
Rerun side (`rerun_logging.py`) can import the same constants without
pulling in each other's heavier dependencies.
"""
from __future__ import annotations

from pathlib import Path

from lafr import LAFR_PATH

PROJECT_ROOT = Path(LAFR_PATH).parent
CFG_ROOT = Path(LAFR_PATH) / "cfg"
