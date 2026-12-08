"""Command-line interface + frozen `PipelineConfig` for the online loop.

`parse_args` returns the argparse `Namespace`; `build_pipeline_config` folds
the `Namespace` + YAML overrides into the frozen `PipelineConfig` consumed by
the rest of the pipeline. No JAX or Rerun imports here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from lafr.online_learning._paths import PROJECT_ROOT, CFG_ROOT


@dataclass(frozen=True)
class PipelineConfig:
    iterations: int
    collect_steps: int
    policy_envs: int
    policy_epochs: int
    residual_epochs: int
    residual_batch_size: int
    residual_models: int
    lr: float
    seed: int
    wind: tuple[float, float, float]
    lap_close_threshold: float
    update_time_scale: bool
    min_time_scale: float
    time_scale_lr: float
    time_scale_grad_clip: float
    ats_safe_weight: float
    ats_error_threshold: float
    ats_barrier_sharpness: float
    ats_horizon_steps: int
    initial_time_scale: float | None
    lap_time_schedule: tuple[float, ...]
    from_start: bool
    continuous_collection: bool
    base_policy_dir: str | None
    output_dir: str
    drone_model_path: str | None
    drone_model_scale: float
    rerun_trail_steps: int
    jit_warmup: bool
    profile_bptt: bool
    show_bptt_progress: bool
    quiet_terminal: bool
    residual_spectral_lambda: float = 1.0e-4
    ats_rot_weight: float = 0.05
    # Real-world-anchored BPTT (paper RASH-BPTT "RA"): when true, BPTT initial
    # states are sampled from the just-collected real rollout with small DR
    # noise, instead of from the reference trajectory.
    policy_anchor_real: bool = True
    policy_anchor_position_std: float = 0.05
    policy_anchor_velocity_std: float = 0.10
    policy_anchor_omega_std: float = 0.05
    policy_anchor_yaw_scale: float = 0.05
    policy_anchor_pitch_roll_scale: float = 0.05
    # sim: simulated plant (rollout_real_world); sitl: chunks flown by lafr_node in PX4 SITL.
    plant: str = "sim"
    exchange_dir: str | None = None
    residual_final_epochs: int = 50


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r") as f:
        data = yaml.safe_load(f)
    return data if data is not None else {}


def load_cli_defaults_from_yaml(path: str | None) -> dict[str, Any]:
    """Read top-level scalar keys from the merged cfg as argparse defaults.

    Nested ``env:`` / ``policy:`` blocks are skipped: those drive env/policy
    construction directly and are not CLI-overridable.
    """
    if path is None:
        return {}
    cfg_path = Path(path).expanduser()
    with cfg_path.open("r") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"CLI config must be a YAML mapping, got {type(raw).__name__}: {cfg_path}")

    defaults: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            continue
        normalized = str(key).replace("-", "_")
        if normalized == "from_start":
            defaults["no_from_start"] = not bool(value)
        elif normalized == "jit_warmup":
            defaults["no_jit_warmup"] = not bool(value)
        else:
            defaults[normalized] = value
    return defaults


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a ROS-free online residual-learning and policy-update loop."
    )
    parser.add_argument("--cfg", type=str, default=None,
                        help="YAML file providing defaults for pipeline CLI options")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--collect-steps", type=int, default=500,
                        help="single-drone collection length; default is 10s at dt=0.02")
    parser.add_argument("--policy-envs", type=int, default=None)
    parser.add_argument("--policy-epochs", type=int, default=None)
    parser.add_argument("--residual-epochs", type=int, default=500)
    parser.add_argument("--residual-batch-size", type=int, default=128)
    parser.add_argument("--residual-models", type=int, default=10)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wind", type=float, nargs=3, default=(8.0, 0.0, 0.0),
                        metavar=("AX", "AY", "AZ"),
                        help="world-frame wind acceleration added to real rollouts [m/s^2]")
    parser.add_argument("--lap-close-threshold", type=float, default=5e-2,
                        help="reference p/v closeness threshold used to detect one loop/lap")
    parser.add_argument("--update-time-scale", action=argparse.BooleanOptionalAction, default=True,
                        help="run closed-loop sensitivity ATS to adapt the reference time scale")
    parser.add_argument("--min-time-scale", type=float, default=0.25,
                        help="lower time-scale bound; smaller values ask the drone to fly faster")
    parser.add_argument("--time-scale-lr", type=float, default=0.45)
    parser.add_argument("--time-scale-grad-clip", type=float, default=1.0)
    parser.add_argument("--ats-safe-weight", type=float, default=0.18)
    parser.add_argument("--ats-error-threshold", type=float, default=0.48)
    parser.add_argument("--ats-barrier-sharpness", type=float, default=8.0)
    parser.add_argument("--ats-horizon-steps", type=int, default=320)
    parser.add_argument("--initial-time-scale", type=float, default=None,
                        help="starting reference time scale; default uses env init_time_scale")
    parser.add_argument("--lap-time-schedule", type=float, nargs="*", default=(),
                        help="target lap times by policy version; overrides alpha updates when provided")
    parser.add_argument("--base-cfg", type=str, default=str(CFG_ROOT / "base.yaml"),
                        help="YAML for base-policy training (run before the online loop)")
    parser.add_argument("--base-log-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "tracking"),
                        help="output dir for base-policy training versions")
    parser.add_argument("--skip-base-training", action="store_true",
                        help="skip base-policy training; requires --base-policy-dir or a previous run")
    parser.add_argument("--base-policy-dir", type=str, default=None,
                        help="run dir or policy_params checkpoint dir; if set, skips base-policy training")
    parser.add_argument("--fresh-policy", action=argparse.BooleanOptionalAction, default=False,
                        help="start from a randomly initialized policy instead of loading a checkpoint")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "online_learning"))
    parser.add_argument("--record-rerun", action=argparse.BooleanOptionalAction, default=True,
                        help="record collection rollouts and metrics to a Rerun .rrd file")
    parser.add_argument("--rerun-path", type=str, default=None,
                        help="Rerun .rrd path; default: <run_dir>/online_learning.rrd")
    parser.add_argument("--drone-model-path", type=str, default=None,
                        help="optional .glb/.gltf/.obj/.stl drone mesh logged to Rerun with pose")
    parser.add_argument("--drone-model-scale", type=float, default=3.0,
                        help="uniform scale applied to the optional Rerun drone mesh")
    parser.add_argument("--rerun-trail-steps", type=int, default=60,
                        help="number of recent samples shown as the drone tail in Rerun; 0 disables it")
    parser.add_argument("--no-from-start", action="store_true",
                        help="allow randomized collection/eval starts instead of figure-8 start")
    parser.add_argument("--continuous-collection", action=argparse.BooleanOptionalAction, default=True,
                        help="carry the final real-world rollout state into the next policy version")
    parser.add_argument("--no-jit-warmup", action="store_true",
                        help="skip precompiling collection, ATS, and BPTT call shapes before timed iterations")
    parser.add_argument("--profile-bptt", action=argparse.BooleanOptionalAction, default=False,
                        help="enable BPTT debug timing callbacks and inference microbenchmarks")
    parser.add_argument("--show-bptt-progress", action=argparse.BooleanOptionalAction, default=True,
                        help="print rich BPTT progress panels from inside the JIT scan")
    parser.add_argument("--quiet-terminal", action=argparse.BooleanOptionalAction, default=True,
                        help="reduce terminal output to compact status lines and spinners")
    parser.add_argument("--residual-spectral-lambda", type=float, default=1.0e-4,
                        help="paper Eq. 5 spectral-norm regularization weight on the residual MLP")
    parser.add_argument("--ats-rot-weight", type=float, default=0.05,
                        help="paper Eq. 8 SO(3) geodesic weight in the ATS tracking-error metric")
    parser.add_argument("--policy-anchor-real", action=argparse.BooleanOptionalAction, default=True,
                        help="seed BPTT initial states from the just-collected real rollout (paper RASH-BPTT 'RA')")
    parser.add_argument("--policy-anchor-position-std", type=float, default=0.05,
                        help="position std (m) of DR around each anchored real state")
    parser.add_argument("--policy-anchor-velocity-std", type=float, default=0.10,
                        help="velocity std (m/s) of DR around each anchored real state")
    parser.add_argument("--policy-anchor-omega-std", type=float, default=0.05,
                        help="body-rate std (rad/s) of DR around each anchored real state")
    parser.add_argument("--policy-anchor-yaw-scale", type=float, default=0.05,
                        help="yaw rotation noise scale around each anchored real state")
    parser.add_argument("--policy-anchor-pitch-roll-scale", type=float, default=0.05,
                        help="pitch/roll rotation noise scale around each anchored real state")
    parser.add_argument("--plant", choices=("sim", "sitl"), default="sim",
                        help="sim: simulated plant; sitl: data flown by lafr_node in PX4 SITL")
    parser.add_argument("--exchange-dir", type=str, default=None,
                        help="--plant sitl: empty dir shared with lafr_node (bundles out, chunks in)")
    parser.add_argument("--residual-final-epochs", type=int, default=50,
                        help="--plant sitl: passes over all flown chunks in the final residual fit")
    parser.add_argument("--yaw-target", choices=("fixed", "centre", "corner"), default=None,
                        help="acc level: override env.yaw_target of the cfg")
    parser.add_argument("--smoke", action="store_true",
                        help="override sizes for a quick import/JIT sanity run")
    cfg_probe, _ = parser.parse_known_args()
    cfg_defaults = load_cli_defaults_from_yaml(cfg_probe.cfg)
    if cfg_defaults:
        parser.set_defaults(**cfg_defaults, cfg=cfg_probe.cfg)
    return parser.parse_args()


def build_pipeline_config(args: argparse.Namespace, online_cfg: dict[str, Any]) -> PipelineConfig:
    env_cfg = online_cfg.get("env", {})
    policy_cfg = online_cfg.get("policy", {})
    policy_envs = args.policy_envs if args.policy_envs is not None else int(env_cfg.get("num_envs", 500))
    policy_epochs = args.policy_epochs if args.policy_epochs is not None else 200
    lr = args.lr if args.lr is not None else float(policy_cfg.get("learning_rate", 0.005))

    cfg = PipelineConfig(
        iterations=args.iterations,
        collect_steps=args.collect_steps,
        policy_envs=policy_envs,
        policy_epochs=policy_epochs,
        residual_epochs=args.residual_epochs,
        residual_batch_size=args.residual_batch_size,
        residual_models=args.residual_models,
        lr=lr,
        seed=args.seed,
        wind=tuple(float(x) for x in args.wind),
        lap_close_threshold=float(args.lap_close_threshold),
        update_time_scale=bool(args.update_time_scale),
        min_time_scale=float(args.min_time_scale),
        time_scale_lr=float(args.time_scale_lr),
        time_scale_grad_clip=float(args.time_scale_grad_clip),
        ats_safe_weight=float(args.ats_safe_weight),
        ats_error_threshold=float(args.ats_error_threshold),
        ats_barrier_sharpness=float(args.ats_barrier_sharpness),
        ats_horizon_steps=int(args.ats_horizon_steps),
        initial_time_scale=args.initial_time_scale,
        lap_time_schedule=tuple(float(x) for x in args.lap_time_schedule),
        from_start=not args.no_from_start,
        continuous_collection=bool(args.continuous_collection),
        base_policy_dir=args.base_policy_dir,
        output_dir=args.output_dir,
        drone_model_path=args.drone_model_path,
        drone_model_scale=float(args.drone_model_scale),
        rerun_trail_steps=int(args.rerun_trail_steps),
        jit_warmup=not args.no_jit_warmup,
        profile_bptt=bool(args.profile_bptt),
        show_bptt_progress=bool(args.show_bptt_progress),
        quiet_terminal=bool(args.quiet_terminal),
        residual_spectral_lambda=float(args.residual_spectral_lambda),
        ats_rot_weight=float(args.ats_rot_weight),
        policy_anchor_real=bool(args.policy_anchor_real),
        policy_anchor_position_std=float(args.policy_anchor_position_std),
        policy_anchor_velocity_std=float(args.policy_anchor_velocity_std),
        policy_anchor_omega_std=float(args.policy_anchor_omega_std),
        policy_anchor_yaw_scale=float(args.policy_anchor_yaw_scale),
        policy_anchor_pitch_roll_scale=float(args.policy_anchor_pitch_roll_scale),
        plant=str(args.plant),
        exchange_dir=args.exchange_dir,
        residual_final_epochs=int(args.residual_final_epochs),
    )
    if args.smoke:
        return PipelineConfig(
            **{
                **asdict(cfg),
                "iterations": 1,
                "collect_steps": 32,
                "policy_envs": 2,
                "policy_epochs": 1,
                "residual_epochs": 1,
                "residual_batch_size": 16,
                "residual_models": 2,
            }
        )
    return cfg
