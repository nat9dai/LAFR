"""Terminal UI: Rich console, status spinner, progress bars, summary panels.

All pure-presentation code for the online-learning pipeline. No JAX, no Rerun,
no I/O — just rendering of strings/tables given precomputed values.

The single shared ``CONSOLE`` instance is imported by other sub-package modules
(notably ``rerun_logging``) so that informational lines from the Rerun side
share styling with the pipeline panels.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


CONSOLE = Console(highlight=False)


def rich_progress_text(current: int, total: int, width: int = 24) -> Text:
    text = Text()
    if int(total) <= 0:
        text.append("[" + "#" * width + "] 0/0", style="green")
        return text
    total = max(1, int(total))
    current = min(max(0, int(current)), total)
    filled = int(round(width * current / total))
    text.append("[", style="dim")
    text.append("#" * filled, style="green")
    text.append("-" * (width - filled), style="dim")
    text.append(f"] {current}/{total}", style="cyan")
    return text


def render_run_header(run_dir: Path, pipe_cfg: Any, args: argparse.Namespace) -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan")
    table.add_column()
    table.add_row("Run dir", str(run_dir))
    table.add_row("Config", str(args.cfg) if args.cfg is not None else "CLI/defaults")
    table.add_row("Wind", str(pipe_cfg.wind))
    table.add_row("Versions", str(pipe_cfg.iterations))
    table.add_row("Policy", f"{pipe_cfg.policy_epochs} epochs x {pipe_cfg.policy_envs} envs")
    table.add_row("Residual", f"{pipe_cfg.residual_epochs} epochs x {pipe_cfg.residual_models} models")
    table.add_row("ATS", "closed-loop sensitivity (β=1/α)")
    table.add_row("Collection", "continuous" if pipe_cfg.continuous_collection else "reset each version")
    table.add_row("Drone model", f"{pipe_cfg.drone_model_path or 'auto/point'} x{pipe_cfg.drone_model_scale:g}")
    table.add_row("Rerun trail", f"{pipe_cfg.rerun_trail_steps} steps")
    table.add_row("Terminal", "quiet" if pipe_cfg.quiet_terminal else "verbose")
    CONSOLE.print(Panel(table, title="Online Learning Pipeline", border_style="cyan"))


def render_version_header(version: int, total: int, scale: float) -> None:
    title = Text()
    title.append(f"Policy version {version}/{total}  ", style="bold")
    title.append_text(rich_progress_text(version, total))
    title.append(f"  alpha={scale:.4f}", style="yellow")
    CONSOLE.print(Panel(title, border_style="blue"))


def render_ats_summary(previous_scale: float, current_scale: float, ats_info: dict[str, float], elapsed_s: float) -> None:
    table = Table(title="ATS CL-sens", show_header=False, box=None)
    table.add_column(style="cyan")
    table.add_column()
    table.add_row("scale", f"{previous_scale:.4f} -> {current_scale:.4f}")
    table.add_row("loss", f"{ats_info['ats_loss']:.4f}")
    table.add_row("grad", f"{ats_info['ats_grad']:.4f}")
    rmse = ats_info.get("rollout_tracking_rmse")
    threshold = ats_info.get("ats_error_threshold")
    if rmse is not None and threshold is not None:
        flag = "[red]over[/red]" if rmse > threshold else "[green]ok[/green]"
        table.add_row("rmse", f"{rmse:.3f} m / thr {threshold:.3f} m  {flag}")
    table.add_row("time", f"{elapsed_s:.2f}s")
    CONSOLE.print(table)


def render_version_summary(row: dict[str, Any], *, collection_s: float, residual_train_s: float, ats_time_scale_s: float, policy_train_s: float) -> None:
    table = Table(title=f"v{row['policy_version']} Summary", header_style="bold cyan")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_column("timing", justify="right")
    table.add_row("lap", f"{float(row['lap_time']):.3f}s", f"collect {collection_s:.1f}s")
    table.add_row("tracking mean", f"{float(row['tracking_error_norm']):.4f} m", f"residual {residual_train_s:.1f}s")
    table.add_row("tracking rmse", f"{float(row['tracking_rmse']):.4f} m", f"ATS {ats_time_scale_s:.1f}s")
    table.add_row("alpha", f"{float(row['time_scale']):.4f}", f"policy {policy_train_s:.1f}s")
    CONSOLE.print(table)


def render_final_summary(run_dir: Path, metrics_path: Path, rerun_path: str | None) -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold green")
    table.add_column()
    table.add_row("Metrics", str(metrics_path))
    table.add_row("Lap plot", str(run_dir / "lap_time_vs_version.png"))
    table.add_row("Error plot", str(run_dir / "tracking_error_vs_version.png"))
    if rerun_path is not None:
        table.add_row("Rerun", str(rerun_path))
    CONSOLE.print(Panel(table, title="Outputs", border_style="green"))


class StatusSpinner:
    """Compact terminal status spinner for long blocking JAX/Python calls."""

    def __init__(self, message: str, *, enabled: bool = True):
        self.message = message
        self.enabled = bool(enabled)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start = 0.0
        self._interactive = bool(CONSOLE.is_terminal)

    def __enter__(self):
        if not self.enabled:
            return self
        self._start = time.perf_counter()
        if not self._interactive:
            CONSOLE.print(f"{self.message} ...", markup=False)
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.enabled:
            return False
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        elapsed = time.perf_counter() - self._start
        status = "failed" if exc_type is not None else "done"
        if self._interactive:
            sys.__stdout__.write(f"\r{self.message} {status} ({elapsed:.1f}s)" + " " * 16 + "\n")
            sys.__stdout__.flush()
        else:
            CONSOLE.print(f"{self.message} {status} ({elapsed:.1f}s)", markup=False)
        return False

    def _spin(self) -> None:
        frames = "/-\\|"
        idx = 0
        while not self._stop.is_set():
            elapsed = time.perf_counter() - self._start
            if self._interactive:
                sys.__stdout__.write(f"\r{self.message} {frames[idx % len(frames)]} {elapsed:.1f}s")
                sys.__stdout__.flush()
            elif elapsed >= 30.0 and idx % 150 == 0:
                CONSOLE.print(f"{self.message} still running ({elapsed:.0f}s)", markup=False)
            idx += 1
            self._stop.wait(0.2)


@contextlib.contextmanager
def suppress_terminal_output(enabled: bool):
    if not enabled:
        yield
        return
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


def run_with_status(message: str, func, *, quiet: bool, suppress_output: bool = True):
    if not quiet:
        CONSOLE.print(message, markup=False)
        return func()
    with StatusSpinner(message, enabled=True):
        with suppress_terminal_output(suppress_output):
            return func()
