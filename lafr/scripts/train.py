"""Train the base trajectory-tracking policy.

This public entrypoint intentionally supports only the tracking model used by
the ROS-free online-learning pipeline.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import yaml
from flax.core import FrozenDict
from flax.training.train_state import TrainState
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from lafr import LAFR_PATH
from lafr.algos import bptt as bptt_mod
from lafr.algos.bptt import train_bptt, _block_chart
from lafr.envs.acc_tracking_env import env_class
from lafr.envs.wrappers import LogWrapper, MinMaxObservationWrapper, VecEnv
from lafr.envs.state_traj_tracking_env import (
    ObsConfig,
    RewardWeights,
    StateTrajTrackingEnv,
)
from lafr.modules.mlp import MLP, add_output_bias
from lafr.objects import Quadrotor


PROJECT_ROOT = Path(LAFR_PATH).parent
CFG_ROOT = Path(LAFR_PATH) / "cfg"
CONSOLE = Console(highlight=False)


@contextlib.contextmanager
def _suppress_stdio():
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


def render_run_header(run_dir: Path, *, num_epochs: int, num_envs: int, lr: float, seed: int, cfg_path: str) -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan")
    table.add_column()
    table.add_row("Run dir", str(run_dir))
    table.add_row("Config", cfg_path)
    table.add_row("Training", f"{num_epochs} epochs x {num_envs} envs  (lr={lr:g}, seed={seed})")
    CONSOLE.print(Panel(table, title="Base Tracking BPTT", border_style="cyan"))


def render_run_summary(
    run_dir: Path,
    *,
    final_return: float,
    final_time_scale: float,
    compile_s: float,
    train_s: float,
) -> None:
    metrics = Table(title="Summary", header_style="bold cyan", show_header=False, box=None)
    metrics.add_column(style="cyan")
    metrics.add_column(justify="right")
    metrics.add_row("final return", f"{final_return:.4f}")
    metrics.add_row("final alpha", f"{final_time_scale:.4f}")
    metrics.add_row("JIT compile time", f"{compile_s:.1f}s")
    metrics.add_row("train time", f"{train_s:.1f}s")
    metrics.add_row("total", f"{compile_s + train_s:.1f}s")
    CONSOLE.print(metrics)

    outputs = Table.grid(padding=(0, 2))
    outputs.add_column(style="bold green")
    outputs.add_column()
    outputs.add_row("Policy", str(run_dir / "policy_params"))
    outputs.add_row("Loss curve", str(run_dir / "loss_curve.png"))
    outputs.add_row("Losses", str(run_dir / "losses.npy"))
    CONSOLE.print(Panel(outputs, title="Outputs", border_style="green"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="tracking", choices=["tracking"])
    parser.add_argument("--log_dir", default="outputs/tracking")
    parser.add_argument("--cfg", default=str(CFG_ROOT / "base.yaml"),
                        help="merged YAML with top-level training params and nested env: / policy: blocks")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", "--train.num_envs", dest="num_envs", type=int, default=None)
    parser.add_argument("--num-epochs", "--train.num_epochs", dest="num_epochs", type=int, default=None)
    parser.add_argument("--lr", "--train.lr", dest="lr", type=float, default=None)
    parser.add_argument("--no-rerun", action="store_true", help="disable Rerun file logging")
    parser.add_argument("--yaw-target", choices=("fixed", "centre", "corner"), default=None,
                        help="acc level: override env.yaw_target of the cfg")
    parser.add_argument("--residual", default=None,
                        help="residual checkpoint (e.g. <online run>/residuals/final): train on nominal + this frozen residual")
    return parser.parse_args()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open("r") as f:
        return yaml.safe_load(f) or {}


def make_versioned_log_dir(base_dir: str | Path) -> Path:
    base = Path(base_dir).expanduser()
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    base.mkdir(parents=True, exist_ok=True)
    versions = []
    for path in glob.glob(str(base / "v*")):
        name = Path(path).name
        try:
            versions.append(int(name.split("_", 1)[0][1:]))
        except (IndexError, ValueError):
            pass
    version = (max(versions) + 1) if versions else 1
    run_dir = base / f"v{version}_{datetime.now().strftime('%m%d_%H%M')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def build_reward_weights(policy_cfg: dict[str, Any]) -> RewardWeights:
    raw = policy_cfg.get("reward_config", {}).get("tracking", {})
    return RewardWeights(**raw)


def build_obs_config(policy_cfg: dict[str, Any]) -> ObsConfig:
    return ObsConfig(**policy_cfg.get("obs_config", {}))


def make_env(env_cfg: dict[str, Any], policy_cfg: dict[str, Any], *, max_steps: int | None = None) -> StateTrajTrackingEnv:
    dr_cfg = env_cfg.get("domain_randomrization", env_cfg.get("domain_randomization", {}))
    dyn_cfg = {
        "high_fidelity_forward": bool(env_cfg.get("high_fidelity_forward", False)),
        "forward_residual": bool(env_cfg.get("forward_residual", False)),
        "backprop_residual": bool(env_cfg.get("backprop_residual", False)),
    }
    quad = Quadrotor.from_name(env_cfg.get("drone_name", "kolibri"), dyn_cfg)
    cls, extra = env_class(env_cfg, dyn_cfg)
    return cls(**extra,
        max_steps_in_episode=int(max_steps if max_steps is not None else env_cfg.get("forward_sim_time", 1.5) / env_cfg.get("dt", 0.02)),
        dt=float(env_cfg.get("dt", 0.02)),
        delay=float(env_cfg.get("delay", 0.02)),
        quad_obj=quad,
        yaw_scale=float(dr_cfg.get("yaw_scale", 0.1)),
        pitch_roll_scale=float(dr_cfg.get("pitch_roll_scale", 0.1)),
        position_std=float(dr_cfg.get("position_std", 0.3)),
        velocity_std=float(dr_cfg.get("velocity_std", 0.5)),
        omega_std=float(dr_cfg.get("omega_std", 0.1)),
        velocity_scale_std=float(dr_cfg.get("velocity_scale_std", 2.0)),
        dr_force_max=float(dr_cfg.get("dr_force_max", 0.0)),
        from_start=False,
        init_time_scale=float(env_cfg.get("init_time_scale", 1.0)),
        min_time_scale=float(env_cfg.get("min_time_scale", 1.0)),
        obs_config=build_obs_config(policy_cfg),
        reward_weights=build_reward_weights(policy_cfg),
        nan_guard=bool(env_cfg.get("nan_guard", False)),
        ref_size=env_cfg.get("ref_size"),
        ref_yaw_deg=float(env_cfg.get("ref_yaw_deg", 0.0)),
        ref_center=env_cfg.get("ref_center"),
        ref_file=env_cfg.get("ref_file"),
    )


def safe_warmup_cosine(peak_value: float, total_epochs: int, warmup_epochs: int):
    warmup_steps = max(int(warmup_epochs), 0)
    decay_steps = max(int(total_epochs) - warmup_steps, 1)
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=peak_value,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=peak_value * 0.05,
    )


def append_summary_csv(path: Path, row: dict[str, Any]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def plot_loss_curve(losses: np.ndarray, save_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    returns = -np.asarray(losses)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(returns, alpha=0.35, label="raw")
    if len(returns) >= 10:
        kernel = np.ones(10) / 10.0
        smooth = np.convolve(returns, kernel, mode="valid")
        ax.plot(np.arange(len(smooth)) + 5, smooth, lw=2, label="smooth")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Return")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train_base_policy(args: argparse.Namespace) -> Path:
    """Train the base tracking policy and return the run directory.

    Importable from :mod:`lafr.online_learning.run_pipeline` so the merged
    pipeline can chain base-policy training with online learning.
    """
    cfg = load_yaml(args.cfg)
    env_cfg = cfg.get("env", {})
    if getattr(args, "yaw_target", None):
        env_cfg["yaw_target"] = args.yaw_target
    residual = getattr(args, "residual", None)
    if residual:
        env_cfg["forward_residual"] = True
        cfg["residual"] = os.path.abspath(residual)  # recorded in source_config.yaml
    policy_cfg = cfg.get("policy", {})

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    num_envs = int(args.num_envs if args.num_envs is not None else cfg.get("num_envs", 2048))
    num_epochs = int(args.num_epochs if args.num_epochs is not None else cfg.get("num_epochs", 500))
    lr = float(args.lr if args.lr is not None else cfg.get("learning_rate", 0.005))
    hidden_dims = [int(x) for x in cfg.get("hidden_dims", [256, 256])]

    run_dir = make_versioned_log_dir(args.log_dir)
    with (run_dir / "source_config.yaml").open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    render_run_header(
        run_dir,
        num_epochs=num_epochs,
        num_envs=num_envs,
        lr=lr,
        seed=seed,
        cfg_path=str(args.cfg),
    )

    with CONSOLE.status("[cyan]Building env and policy[/cyan]..."):
        with _suppress_stdio():
            raw_env = make_env(env_cfg, policy_cfg)
            schedule = safe_warmup_cosine(
                peak_value=lr,
                total_epochs=num_epochs,
                warmup_epochs=int(cfg.get("lr_warmup_epochs", 0)),
            )
            raw_env._lr_schedule = schedule
            env = VecEnv(LogWrapper(MinMaxObservationWrapper(raw_env)))

            key = jax.random.PRNGKey(seed)
            key, key_init, key_reset = jax.random.split(key, 3)
            obs_dim = raw_env.observation_space.shape[0]
            feature_list = [obs_dim, *hidden_dims, raw_env.action_space.shape[0]]
            model = MLP(feature_list=feature_list)
            params = model.init(key_init, jnp.zeros(obs_dim))
            # Thrust far above 0 N (Charpi floor 9.4 N): a zero-init output sits below the clip,
            # which passes no gradient, so start the policy at hover instead.
            if policy_cfg.get("init_hover_bias", False):
                params = add_output_bias(params, raw_env.hovering_action)
            tx = optax.chain(
                optax.clip_by_global_norm(float(cfg.get("max_grad_norm", 1.0))),
                optax.adam(schedule),
            )
            train_state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)

            env_state, obs = env.reset(jax.random.split(key_reset, num_envs))
            current_time_scale = raw_env.init_time_scale
    start = time.time()

    key, train_key = jax.random.split(key)

    progress = {"returns": [], "epoch": 0, "first_epoch_t": None}

    def _on_epoch(data):
        episode, loss, *_ = data
        if progress["first_epoch_t"] is None:
            progress["first_epoch_t"] = time.time()
        progress["returns"].append(-float(loss))
        progress["epoch"] = int(episode)

    bptt_mod.ENABLE_PROGRESS_LOGGING = True
    bptt_mod._print_training_progress = _on_epoch
    bptt_mod.NUM_EPOCHS_PER_CALLBACK = max(num_epochs // 100, 1)

    live_console = Console(file=sys.__stdout__, highlight=False)

    def _render_panel():
        returns = progress["returns"]
        title = f"Training BPTT  Epoch {progress['epoch']}/{num_epochs}"
        if not returns:
            return Panel("[dim]JIT compiling...[/dim]", title=title, border_style="yellow", padding=(0, 1))
        chart = "\n".join(_block_chart(returns, returns[-1], width=60, height=8))
        title = f"{title}  return={returns[-1]:.4f}"
        return Panel(chart, title=title, border_style="yellow", padding=(0, 1))

    stop_evt = threading.Event()

    def _ticker(live: Live):
        while not stop_evt.is_set():
            live.update(_render_panel())
            stop_evt.wait(0.25)

    with Live(_render_panel(), console=live_console, refresh_per_second=4, transient=False) as live:
        ticker = threading.Thread(target=_ticker, args=(live,), daemon=True)
        ticker.start()
        with _suppress_stdio():
            result = train_bptt(
                env=env,
                env_state=env_state,
                obs=obs,
                train_state=train_state,
                num_epochs=num_epochs,
                num_steps_per_epoch=raw_env.max_steps_in_episode,
                num_envs=num_envs,
                res_model_params=FrozenDict(ocp.PyTreeCheckpointer().restore(os.path.abspath(residual)))
                if residual else FrozenDict({}),
                key=train_key,
                init_time_scale=current_time_scale,
                start_epoch=0,
            )
            jax.block_until_ready(result["metrics"])
        stop_evt.set()
        ticker.join()
        live.update(_render_panel())
    runner_state = result["runner_state"]
    train_state = runner_state.train_state
    current_time_scale = result.get("final_time_scale", current_time_scale)
    losses = np.asarray(result["metrics"])
    time_scales = np.asarray(result["time_scales"])
    end = time.time()
    elapsed = end - start
    first_epoch_t = progress["first_epoch_t"]
    if first_epoch_t is None:
        compile_s, train_s = elapsed, 0.0
    else:
        compile_s = first_epoch_t - start
        train_s = end - first_epoch_t

    ckpt_data = {
        "params": train_state.params,
        "feature_list": np.asarray(feature_list),
        "task": np.asarray(list(b"tracking")),
        "time_scale": np.asarray(current_time_scale),
    }
    ckptr = ocp.PyTreeCheckpointer()
    ckptr.save(str((run_dir / "policy_params").resolve()), ckpt_data, force=True)
    ckptr.save(str((run_dir / "best_policy_params").resolve()), ckpt_data, force=True)

    np.save(run_dir / "losses.npy", losses)
    np.save(run_dir / "time_scales.npy", time_scales)
    plot_loss_curve(losses, run_dir / "loss_curve.png")

    summary = {
        "version": run_dir.name,
        "task": "tracking",
        "epochs": num_epochs,
        "envs": num_envs,
        "lr": lr,
        "compile_time_s": round(compile_s, 2),
        "train_time_s": round(train_s, 2),
        "total_time_s": round(elapsed, 2),
        "final_return": round(-float(losses[-1]), 6),
        "final_time_scale": round(float(np.asarray(current_time_scale)), 6),
    }
    with (run_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    append_summary_csv(run_dir.parent / "summary.csv", summary)

    render_run_summary(
        run_dir,
        final_return=-float(losses[-1]),
        final_time_scale=float(np.asarray(current_time_scale)),
        compile_s=compile_s,
        train_s=train_s,
    )
    return run_dir


def main() -> None:
    args = parse_args()
    train_base_policy(args)


if __name__ == "__main__":
    main()
