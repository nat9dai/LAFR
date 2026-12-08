"""Online residual-learning + policy-update pipeline — top-level entry point.

This file is intentionally thin. It chains the sub-modules in this package
(`cli`, `env_setup`, `pipeline`, `rerun_logging`, `io`, `tui`) into one
end-to-end run: parse CLI → train base policy → build envs → JIT warmup →
per-version (collect → train residual → ATS step → train policy → log).

Run with::

    python -m lafr.online_learning.run_pipeline --cfg lafr/cfg/online.yaml
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as np
import yaml

from lafr.algos import bptt as bptt_algos
from lafr.online_learning._paths import CFG_ROOT
from lafr.online_learning.cli import (
    build_pipeline_config,
    load_yaml,
    parse_args,
)
from lafr.online_learning.env_setup import (
    find_reference_lap_time,
    init_policy,
    make_raw_env,
    make_time_scale_schedule,
    make_train_state,
    run_base_training,
    wrap_train_env,
)
from lafr.online_learning.io import (
    append_metrics,
    make_run_dir,
    plot_metric,
    resolve_policy_checkpoint,
    save_policy,
    save_residual,
)
from lafr.online_learning.pipeline import (
    build_ats_step,
    _rollout_tracking_rmse,
    build_collection_row,
    make_residual_dataset,
    rollout_real_world,
    train_policy_once,
    train_residual_model,
    update_time_scale_with_ats,
    warmup_pipeline_jit,
)
from lafr.online_learning.fit_residual import fit_residual
from lafr.online_learning.sitl_bridge import (
    is_aborted,
    load_thrust_curve,
    make_bundle,
    prepare_exchange_dir,
    wait_for_sitl_rollout,
)
from lafr.online_learning.sitl_flight import save_bundle
from lafr.online_learning.rerun_logging import (
    log_drone_asset_to_rerun,
    log_rollout_to_rerun,
    log_version_metrics_to_rerun,
    resolve_drone_model_path,
    send_rerun_blueprint,
    setup_rerun_recording,
)
from lafr.online_learning.tui import (
    CONSOLE,
    render_ats_summary,
    render_final_summary,
    render_run_header,
    render_version_header,
    render_version_summary,
    run_with_status,
)



def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    args = parse_args()
    cfg_path = Path(args.cfg) if args.cfg else CFG_ROOT / "online.yaml"
    cfg = load_yaml(cfg_path)
    cfg.setdefault("env", {})
    cfg.setdefault("policy", {})
    if args.yaw_target:
        cfg["env"]["yaw_target"] = args.yaw_target

    if not args.skip_base_training and args.base_policy_dir is None and not args.fresh_policy:
        args.base_policy_dir = run_base_training(args)

    pipe_cfg = build_pipeline_config(args, cfg)
    sitl = pipe_cfg.plant == "sitl"
    if sitl:
        exchange_dir = prepare_exchange_dir(pipe_cfg.exchange_dir)
        thrust_curve = load_thrust_curve(cfg["env"].get("drone_name", "kolibri"))
    bptt_algos.ENABLE_PROFILING = bool(pipe_cfg.profile_bptt)
    bptt_algos.ENABLE_PROGRESS_LOGGING = bool(pipe_cfg.show_bptt_progress)
    quiet = bool(pipe_cfg.quiet_terminal)
    cfg["env"]["min_time_scale"] = pipe_cfg.min_time_scale
    run_dir = make_run_dir(pipe_cfg.output_dir)

    with (run_dir / "pipeline_config.json").open("w") as f:
        json.dump(asdict(pipe_cfg), f, indent=2)
    with (run_dir / "source_config.yaml").open("w") as f:
        yaml.safe_dump(cfg, f)

    render_run_header(run_dir, pipe_cfg, args)
    rr, rerun_path = setup_rerun_recording(run_dir, args.rerun_path) if args.record_rerun else (None, None)
    drone_model_path = resolve_drone_model_path(pipe_cfg.drone_model_path) if rr is not None else None
    if rr is not None:
        if pipe_cfg.drone_model_path and drone_model_path is None:
            CONSOLE.print(f"[yellow]Drone model not found; using point marker:[/yellow] {pipe_cfg.drone_model_path}")
        log_drone_asset_to_rerun(rr, drone_model_path)

    train_steps = int(float(cfg["env"].get("forward_sim_time", 1.5)) / float(cfg["env"].get("dt", 0.02)))
    learner_raw = run_with_status(
        "Build learner environment",
        lambda: make_raw_env(
            cfg,
            high_fidelity=False,
            forward_residual=True,
            from_start=False,
            max_steps=train_steps,
        ),
        quiet=quiet,
    )
    learner_env = wrap_train_env(learner_raw)
    real_raw = run_with_status(
        "Build high-fidelity real-world environment",
        lambda: make_raw_env(
            cfg,
            high_fidelity=bool(cfg.get("plant_high_fidelity", True)),
            forward_residual=False,
            from_start=pipe_cfg.from_start,
            max_steps=pipe_cfg.collect_steps + 1,
        ),
        quiet=quiet,
    )
    if rr is not None:
        send_rerun_blueprint(rr, real_raw.world_box.min, real_raw.world_box.max, acc=hasattr(real_raw, "yaw_point"))

    key = jax.random.PRNGKey(pipe_cfg.seed)
    key, key_policy = jax.random.split(key)
    checkpoint = None if (args.fresh_policy or (args.smoke and args.base_policy_dir is None)) else resolve_policy_checkpoint(pipe_cfg.base_policy_dir)
    if sitl and (checkpoint is None or not checkpoint.exists()):
        raise SystemExit(f"--plant sitl flies a trained base policy only; got "
                         f"{checkpoint or 'a fresh policy (--fresh-policy / --smoke)'} which does not exist")
    model, params, feature_list = run_with_status(
        "Load base policy",
        lambda: init_policy(
            learner_raw.observation_space.shape[0],
            learner_raw.action_space.shape[0],
            cfg["policy"],
            key_policy,
            checkpoint,
        ),
        quiet=quiet,
    )
    if quiet:
        CONSOLE.print(f"[bold]Base policy:[/bold] {checkpoint if checkpoint is not None else 'fresh initialization'}")
    train_state = make_train_state(model, params, pipe_cfg.lr)

    rows: list[dict[str, Any]] = []
    metrics_path = run_dir / "metrics.csv"
    base_lap_time = find_reference_lap_time(real_raw, pipe_cfg.lap_close_threshold)
    time_scale_schedule = make_time_scale_schedule(
        pipe_cfg.lap_time_schedule,
        base_lap_time=base_lap_time,
        min_time_scale=pipe_cfg.min_time_scale,
        max_time_scale=float(cfg["env"].get("init_time_scale", 1.0)),
    )
    if time_scale_schedule:
        CONSOLE.print(
            "Using scheduled lap targets: "
            + ", ".join(f"{lap:.2f}s(alpha={alpha:.3f})" for lap, alpha in zip(pipe_cfg.lap_time_schedule, time_scale_schedule))
        )
    current_time_scale = float(
        time_scale_schedule[0]
        if time_scale_schedule
        else (
            pipe_cfg.initial_time_scale
            if pipe_cfg.initial_time_scale is not None
            else cfg["env"].get("init_time_scale", 1.0)
        )
    )

    save_policy(run_dir, 0, train_state.params, feature_list, current_time_scale)
    if sitl:
        published: dict[int, tuple[Any, float]] = {}

        def publish(bundle_version: int, params: Any, alpha: float) -> None:
            save_bundle(exchange_dir, make_bundle(bundle_version, params, real_raw, alpha, thrust_curve,
                                                  pipe_cfg.collect_steps))
            published[bundle_version] = (params, alpha)

        bundle_version = 0
        publish(0, train_state.params, current_time_scale)
        good = {0: published[0]}  # versions that flew within the ATS error threshold

        def rollback(iteration: int) -> None:
            """The flying version aborted: forget it (and copies of it), republish the newest good one."""
            nonlocal bundle_version, train_state, current_time_scale
            aborted, bad = bundle_version, published[bundle_version][0]
            for v in [v for v, (p, _) in good.items() if p is bad]:
                del good[v]
            if not good:  # the base policy aborted (e.g. an engage glitch): offer it again
                good[0] = published[0]
            restored = max(good)
            params, current_time_scale = good[restored]
            train_state = make_train_state(model, params, pipe_cfg.lr)
            bundle_version += 1
            publish(bundle_version, params, current_time_scale)
            good[bundle_version] = published[bundle_version]
            with (run_dir / "rollbacks.jsonl").open("a") as f:
                f.write(json.dumps({"iteration": iteration, "aborted_version": aborted,
                                    "restored_version": restored, "alpha": current_time_scale}) + "\n")
            CONSOLE.print(f"[bold red]Policy v{aborted} aborted in flight[/bold red]: rolled back to "
                          f"v{restored} (alpha={current_time_scale:.3f}), republished as v{bundle_version}")

    ats_step = (
        build_ats_step(learner_raw, model, pipe_cfg)
        if pipe_cfg.update_time_scale and not time_scale_schedule
        else None
    )
    if pipe_cfg.jit_warmup:
        warmup_key = jax.random.fold_in(key, 99173)
        warmup_s = run_with_status(
            "Prewarm fixed-shape JAX kernels",
            lambda: warmup_pipeline_jit(
                learner_raw=learner_raw,
                learner_env=learner_env,
                real_raw=real_raw,
                model=model,
                train_state=train_state,
                cfg=pipe_cfg,
                key=warmup_key,
                current_time_scale=current_time_scale,
                ats_step=ats_step,
            ),
            quiet=quiet,
        )
        CONSOLE.print(f"[green]JIT warmup completed[/green] in {warmup_s:.2f}s [dim](excluded from per-version metrics)[/dim]")

    real_collection_state = None
    real_collection_time_scale: float | None = None
    rerun_step_offset = 0
    rerun_trail_prefix: np.ndarray | None = None
    for version in range(pipe_cfg.iterations + 1):
        if version < len(time_scale_schedule):
            current_time_scale = time_scale_schedule[version]
        iter_start = time.perf_counter()
        render_version_header(version, pipe_cfg.iterations, current_time_scale)

        key, key_collect = jax.random.split(key)
        collect_start = time.perf_counter()
        if sitl:
            rollout = run_with_status(
                f"  - wait for SITL flight of policy v{bundle_version} ({pipe_cfg.collect_steps} steps)",
                lambda: wait_for_sitl_rollout(exchange_dir, real_raw, bundle_version, current_time_scale),
                quiet=quiet,
                suppress_output=False,
            )
            if rollout is None:
                rollback(version)
                continue
            if _rollout_tracking_rmse(real_raw, rollout) < pipe_cfg.ats_error_threshold:
                good[bundle_version] = published[bundle_version]
        else:
            rollout = run_with_status(
                f"  - collect real-world data ({pipe_cfg.collect_steps} steps)",
                lambda: rollout_real_world(
                    real_raw,
                    model,
                    train_state.params,
                    num_envs=1,
                    num_steps=pipe_cfg.collect_steps,
                    key=key_collect,
                    wind=pipe_cfg.wind,
                    time_scale=current_time_scale,
                    initial_state=real_collection_state if pipe_cfg.continuous_collection else None,
                    previous_time_scale=real_collection_time_scale if pipe_cfg.continuous_collection else None,
                ),
                quiet=quiet,
            )
        if pipe_cfg.continuous_collection and not sitl:
            real_collection_state = rollout["final_state"]
            real_collection_time_scale = current_time_scale
        collection_s = time.perf_counter() - collect_start
        dataset = make_residual_dataset(
            rollout,
            mass=float(real_raw.quadrotor._mass),
            dt=float(real_raw.dt),
            mask=rollout.get("dt_mask"),
        )
        np.save(run_dir / f"dataset_v{version:03d}.npy", dataset)

        if version >= pipe_cfg.iterations:
            total_s = time.perf_counter() - iter_start
            row = build_collection_row(
                version, real_raw, rollout, pipe_cfg.lap_close_threshold, dataset.shape[0],
                collection_s, 0.0, 0.0, 0.0, total_s,
            )
            append_metrics(metrics_path, row)
            rows.append(row)
            if rr is not None:
                rerun_trail_prefix = run_with_status(
                    "  - write Rerun logs",
                    lambda: (
                        log_rollout_to_rerun(
                            rr,
                            real_raw,
                            rollout,
                            version,
                            global_step_offset=rerun_step_offset,
                            drone_model_scale=pipe_cfg.drone_model_scale,
                            trail_steps=pipe_cfg.rerun_trail_steps,
                            trail_prefix=rerun_trail_prefix,
                            wind=pipe_cfg.wind,
                        ),
                        log_version_metrics_to_rerun(rr, row),
                    )[0],
                    quiet=quiet,
                )
                rerun_step_offset += int(rollout["p1"].shape[0])
            render_version_summary(row, collection_s=collection_s, residual_train_s=0.0, ats_time_scale_s=0.0, policy_train_s=0.0)
            break

        residual_params, residual_train_s = run_with_status(
            f"  - train residual ({pipe_cfg.residual_epochs} epochs, {pipe_cfg.residual_models} models)",
            lambda: train_residual_model(
                dataset,
                num_models=pipe_cfg.residual_models,
                epochs=pipe_cfg.residual_epochs,
                batch_size=pipe_cfg.residual_batch_size,
                dt=float(real_raw.dt),
                spectral_lambda=pipe_cfg.residual_spectral_lambda,
                **real_raw.residual_kwargs,
            ),
            quiet=quiet,
        )
        save_residual(run_dir, version, residual_params)

        ats_time_scale_s = 0.0
        ats_info: dict[str, float] | None = None
        if pipe_cfg.update_time_scale and not time_scale_schedule:
            previous_time_scale = current_time_scale
            current_time_scale, ats_info = run_with_status(
                "  - update time scale with ATS",
                lambda: update_time_scale_with_ats(
                    learner_raw,
                    model,
                    train_state.params,
                    residual_params,
                    rollout,
                    current_time_scale,
                    pipe_cfg,
                    ats_step,
                ),
                quiet=quiet,
            )
            ats_time_scale_s = float(ats_info["wall_time_s"])
            with (run_dir / f"ats_time_scale_v{version:03d}.json").open("w") as f:
                json.dump(
                    {
                        "policy_version": version,
                        **ats_info,
                    },
                    f,
                    indent=2,
                )
            render_ats_summary(previous_time_scale, current_time_scale, ats_info, ats_time_scale_s)

        train_time_scale = (
            time_scale_schedule[version + 1]
            if version + 1 < len(time_scale_schedule)
            else current_time_scale
        )
        if time_scale_schedule:
            CONSOLE.print(
                f"Scheduled policy update: train v{version + 1} at "
                f"scale={train_time_scale:.4f}, target_lap={train_time_scale * base_lap_time:.3f}s"
            )

        train_state, key, losses, time_scales, current_time_scale, policy_train_s = run_with_status(
            f"  - train policy ({pipe_cfg.policy_epochs} epochs, {pipe_cfg.policy_envs} envs)",
            lambda: train_policy_once(
                learner_raw,
                learner_env,
                train_state,
                residual_params,
                num_envs=pipe_cfg.policy_envs,
                num_epochs=pipe_cfg.policy_epochs,
                key=key,
                time_scale=train_time_scale,
                rollout=rollout,
                cfg=pipe_cfg,
            ),
            quiet=quiet and not pipe_cfg.show_bptt_progress,
            suppress_output=not pipe_cfg.show_bptt_progress,
        )
        np.save(run_dir / f"policy_losses_v{version:03d}.npy", losses)
        np.save(run_dir / f"time_scales_v{version:03d}.npy", time_scales)
        save_policy(run_dir, version + 1, train_state.params, feature_list, current_time_scale)
        if sitl:
            if is_aborted(exchange_dir, bundle_version):  # it aborted while we trained on its chunk
                rollback(version)
            else:
                bundle_version += 1
                publish(bundle_version, train_state.params, current_time_scale)

        total_s = time.perf_counter() - iter_start
        row = build_collection_row(
            version, real_raw, rollout, pipe_cfg.lap_close_threshold, dataset.shape[0],
            collection_s, residual_train_s, policy_train_s, ats_time_scale_s, total_s, ats_info,
        )
        append_metrics(metrics_path, row)
        rows.append(row)
        if rr is not None:
            rerun_trail_prefix = run_with_status(
                "  - write Rerun logs",
                lambda: (
                    log_rollout_to_rerun(
                        rr,
                        real_raw,
                        rollout,
                        version,
                        global_step_offset=rerun_step_offset,
                        drone_model_scale=pipe_cfg.drone_model_scale,
                        trail_steps=pipe_cfg.rerun_trail_steps,
                        trail_prefix=rerun_trail_prefix,
                        wind=pipe_cfg.wind,
                    ),
                    log_version_metrics_to_rerun(rr, row),
                )[0],
                quiet=quiet,
            )
            rerun_step_offset += int(rollout["p1"].shape[0])
        render_version_summary(row, collection_s=collection_s, residual_train_s=residual_train_s, ats_time_scale_s=ats_time_scale_s, policy_train_s=policy_train_s)

    if sitl:
        final_path, final_rows = run_with_status(
            "Fit final residual on every flown chunk",
            lambda: fit_residual(exchange_dir, run_dir, real_raw, epochs=pipe_cfg.residual_final_epochs,
                                 num_models=pipe_cfg.residual_models,
                                 batch_size=pipe_cfg.residual_batch_size,
                                 spectral_lambda=pipe_cfg.residual_spectral_lambda),
            quiet=quiet,
        )
        CONSOLE.print(f"[green]Final residual[/green] {final_path} ({final_rows} transitions)")
    plot_metric(rows, "lap_time", "Lap time [s]", run_dir / "lap_time_vs_version.png")
    plot_metric(rows, "tracking_error_norm", "Tracking position error norm [m]", run_dir / "tracking_error_vs_version.png")
    plot_metric(rows, "time_scale", "Reference time scale", run_dir / "time_scale_vs_version.png")
    render_final_summary(run_dir, metrics_path, rerun_path)


if __name__ == "__main__":
    main()
