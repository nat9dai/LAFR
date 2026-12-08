"""Rerun (rerun.io) recording for the online-learning pipeline.

All entity definitions, blueprint configuration, and per-rollout logging
calls live here. Rerun is an optional import — every public function fails
soft (warns via CONSOLE) when ``import rerun`` is unavailable, so the rest
of the pipeline continues to work without it.
"""
from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import numpy as np

from lafr import LAFR_PATH
from lafr.envs.state_traj_tracking_env import StateTrajTrackingEnv
from lafr.objects import TrajColumns
from lafr.online_learning.sitl_flight import heading_command
from lafr.online_learning._paths import PROJECT_ROOT
from lafr.online_learning.tui import CONSOLE


def setup_rerun_recording(run_dir: Path, rerun_path: str | None):
    if rerun_path is None:
        rerun_path = str(run_dir / "online_learning.rrd")
    try:
        import rerun as rr  # type: ignore
    except Exception as exc:
        CONSOLE.print(f"[yellow]Rerun unavailable; skipping recording:[/yellow] {exc}")
        return None, None

    rr.init("lafr_online_learning", spawn=False)
    sinks = [rr.FileSink(rerun_path)]
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(1.0)
    try:
        sock.connect(("127.0.0.1", 9877))
        sinks.append(rr.GrpcSink("rerun+http://127.0.0.1:9877/proxy"))
        CONSOLE.print("[green]Connected to live Rerun viewer[/green] at 127.0.0.1:9877")
    except (ConnectionRefusedError, OSError, socket.timeout):
        pass
    finally:
        sock.close()
    rr.set_sinks(*sinks)
    CONSOLE.print(f"[bold]Rerun recording:[/bold] {rerun_path}")
    return rr, rerun_path


def send_rerun_blueprint(rr, world_box_low, world_box_high, acc: bool = False) -> None:
    """Send the Rerun blueprint with an explicit fixed eye for the 3D view.

    acc: the omega/thrust panels show the acc command vs the lagged acceleration and the heading turn.

    Pinning the eye prevents the camera from auto-fitting (and visibly
    shaking) every frame as animated entities like the wind arrows move,
    until the user clicks the view.
    """
    try:
        import rerun.blueprint as rrb  # type: ignore
        from rerun.components import Corner2D  # type: ignore
    except Exception as exc:
        CONSOLE.print(f"[yellow]Rerun blueprint unavailable:[/yellow] {exc}")
        return

    low = np.asarray(world_box_low, dtype=np.float32)
    high = np.asarray(world_box_high, dtype=np.float32)
    center = ((low + high) / 2.0).astype(np.float32)
    diag = float(np.linalg.norm(high - low))
    eye_offset = np.array([0.6, -0.6, 0.45], dtype=np.float32) * diag
    eye_position = (center + eye_offset).astype(np.float32)

    try:
        spatial_view = rrb.Spatial3DView(
            name="3D view",
            origin="/world",
            contents="/world/**",
            eye_controls=rrb.archetypes.EyeControls3D(
                position=eye_position.tolist(),
                look_target=center.tolist(),
                eye_up=[0.0, 0.0, 1.0],
            ),
        )
        # One TimeSeriesView per logical signal — Rerun groups all scalars
        # under a view's origin into a single chart, so /timeseries/omega/* (six
        # entities: cmd_x/y/z + fdb_x/y/z) renders as one body-rate figure with
        # six overlaid traces, and similarly for speed/thrust. The remaining
        # tracking-error and time-scale streams keep dedicated panels so they
        # stay visible after switching to this explicit blueprint.
        # Body rate has 6 traces (cmd × xyz + fdb × xyz), so its legend is much
        # taller than the other views'. Rerun's default legend corner is at the
        # top-left, which then overlaps the Y-axis tick labels and hides them.
        # Pinning the legend to the right side fixes that without shrinking it.
        omega_legend = rrb.PlotLegend(corner=Corner2D.RightTop)
        # Rerun's tick step is auto-chosen from the visible Y range (step 1, 2,
        # 5, 10, ...). Pinned to ±7 rad/s = 1 rad/s headroom above the body-rate
        # limit of ±6 rad/s; this typically picks step 2 ticks. zoom_lock=False
        # leaves pan/zoom enabled for inspecting any rare excursions.
        omega_axis_y = rrb.ScalarAxis(range=(-16.0, 16.0) if acc else (-7.0, 7.0), zoom_lock=False)
        timeseries_panel = rrb.Vertical(
            rrb.TimeSeriesView(origin="/timeseries/speed", name="Speed [m/s]"),
            rrb.TimeSeriesView(
                origin="/timeseries/omega",
                name="Acc cmd / lagged [m/s^2]" if acc else "Body rate [rad/s]",
                plot_legend=omega_legend,
                axis_y=omega_axis_y,
            ),
            rrb.TimeSeriesView(origin="/timeseries/thrust", name="Heading turn cmd [rad]" if acc else "Thrust cmd"),
            rrb.TimeSeriesView(origin="/timeseries/tracking_error", name="Tracking error [m]"),
            rrb.TimeSeriesView(origin="/timeseries/time_scale", name="Time scale α"),
            name="Time series",
        )
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Horizontal(spatial_view, timeseries_panel, column_shares=[2, 1]),
                rrb.TimePanel(timeline="sim_time"),
                collapse_panels=True,
            ),
            make_active=True,
            make_default=True,
        )
    except Exception as exc:
        CONSOLE.print(f"[yellow]Could not configure Rerun blueprint:[/yellow] {exc}")


def resolve_drone_model_path(path: str | None) -> Path | None:
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path).expanduser())
    for suffix in ("glb", "gltf", "obj", "stl"):
        candidates.append(Path(LAFR_PATH) / "objects" / f"kolibri.{suffix}")

    for candidate in candidates:
        candidate = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
        if candidate.exists():
            return candidate
    return None


def log_drone_asset_to_rerun(rr, model_path: Path | None) -> None:
    """Set up the drone visualization frame.

    Drones are drawn per-step as a body-frame RGB triad in `log_rollout_to_rerun`
    (red=body x, green=body y, blue=body z), so we no longer log a glTF mesh
    here — the WASM web viewer's mesh-extension support is too narrow to
    reliably render compressed Asset3D payloads. This function just sets the
    world coordinate convention.
    """
    try:
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    except Exception:
        pass


def rerun_version_color(version: int) -> np.ndarray:
    """Version palette from slow/cool to fast/warm for Rerun trajectory segments."""
    palette = np.asarray(
        [
            [31, 119, 180],
            [23, 190, 207],
            [44, 160, 44],
            [188, 189, 34],
            [255, 187, 120],
            [255, 127, 14],
            [214, 39, 40],
            [148, 103, 189],
            [227, 119, 194],
        ],
        dtype=np.uint8,
    )
    return palette[int(version) % len(palette)]


# --- Rerun in-scene label rasterization ---------------------------------------
#
# Rerun 0.31 has no font-size component for 3D labels; `Points3D(labels=...)`
# always renders as a fixed-pixel screen-space billboard, so the policy-version
# annotation in `online_learning.rrd` reads as a postage stamp at typical zoom
# levels. We instead rasterize the text to a binary mask with PIL and log every
# lit pixel as a `Points3D` row in world coordinates. Radii are then in world
# units and zoom-scale as geometry. Cost is ~2k rows per version (<25k total
# across 11 versions), negligible vs. the rest of the recording.
_LABEL_PALETTE_RAW = np.array(
    [[31, 119, 180], [23, 190, 207], [44, 160, 44], [188, 189, 34],
     [255, 187, 120], [255, 127, 14], [214, 39, 40], [148, 103, 189], [227, 119, 194]],
    dtype=np.float32,
)
# Same palette as rerun_version_color, mixed 1:1 with white so small text dots
# stay legible on the dark 3D-view background.
_LABEL_PALETTE = np.clip(_LABEL_PALETTE_RAW * 0.5 + 127.5, 0, 255).astype(np.uint8)
_LABEL_ALPHA = 178                # ≈ 0.7 opacity
_TEXT_WORLD_HEIGHT = 0.40         # world units
_DOT_RADIUS = 0.008               # world units; dots overlap into solid glyphs

_LABEL_FONT = None


def _get_label_font():
    """Lazy-load a 24px bold font; fall back to PIL's bitmap default."""
    global _LABEL_FONT
    if _LABEL_FONT is not None:
        return _LABEL_FONT
    from PIL import ImageFont
    try:
        _LABEL_FONT = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24
        )
    except (OSError, IOError):
        _LABEL_FONT = ImageFont.load_default()
    return _LABEL_FONT


def _rasterize_label_points(text: str, anchor: np.ndarray) -> np.ndarray:
    """Lit pixels of ``text`` mapped into the world XY plane centered at
    ``anchor``. Text lies flat, normal along +Z (readable from above)."""
    from PIL import Image, ImageDraw
    font = _get_label_font()
    bbox = font.getbbox(text)
    w_px, h_px = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 2
    img = Image.new("L", (w_px + 2 * pad, h_px + 2 * pad), 0)
    ImageDraw.Draw(img).text(
        (pad - bbox[0], pad - bbox[1]), text, fill=255, font=font
    )
    arr = np.array(img)
    H, W = arr.shape
    ys, xs = np.where(arr > 128)
    s = _TEXT_WORLD_HEIGHT / H
    x = anchor[0] + (xs - W / 2.0) * s
    y = anchor[1] + (H / 2.0 - ys) * s
    z = np.full_like(x, anchor[2], dtype=np.float32)
    return np.stack([x.astype(np.float32), y, z.astype(np.float32)], axis=1)


def _log_wind_arrows_to_rerun(
    rr,
    raw_env: StateTrajTrackingEnv,
    wind: tuple[float, float, float],
    version: int,
    global_steps: np.ndarray,
    global_times: np.ndarray,
) -> None:
    """Log a half-transparent grid of arrows drifting along the wind vector.

    No-op when ||wind|| is effectively zero. Arrows live at ``world/wind`` and
    are emitted via ``send_columns`` so they share the exact timeline indexing
    of the drone log (same start/end timestamps per rollout).
    """
    wind_arr = np.asarray(wind, dtype=np.float32)
    wind_mag = float(np.linalg.norm(wind_arr))
    if wind_mag < 1e-6:
        return

    num_steps = int(global_steps.shape[0])
    if num_steps == 0:
        return

    box_min = np.asarray(raw_env.world_box.min, dtype=np.float32)
    box_max = np.asarray(raw_env.world_box.max, dtype=np.float32)
    box_size = box_max - box_min

    # 5 x 5 x 2 lattice inside the world bounding box.
    xs = np.linspace(box_min[0], box_max[0], 5, endpoint=False, dtype=np.float32)
    ys = np.linspace(box_min[1], box_max[1], 5, endpoint=False, dtype=np.float32)
    zs = np.linspace(box_min[2], box_max[2], 2, endpoint=False, dtype=np.float32)
    base = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    n_arrows = base.shape[0]

    direction = wind_arr / wind_mag
    # Halved from the original (0.5 + 0.35·|w|, [0.4, 3.0]) so the arrow grid
    # reads as a subtle background field instead of cluttering the foreground.
    arrow_len = float(np.clip(0.25 + 0.175 * wind_mag, 0.2, 1.5))
    vector_template = (direction * arrow_len).astype(np.float32)
    # Alpha 127 (≈0.5) instead of 170 (≈0.67) for the same reason.
    color = np.array([90, 170, 255, 127], dtype=np.uint8)

    drift_speed = max(wind_mag, 0.5)
    # Per-step origins drift along the wind, wrapped to stay inside the box.
    offsets = (drift_speed * global_times.astype(np.float32))[:, None] * direction[None, :]
    origins_per_step = ((base[None, :, :] + offsets[:, None, :] - box_min) % box_size) + box_min
    all_origins = origins_per_step.reshape(num_steps * n_arrows, 3).astype(np.float32)

    all_vectors = np.tile(vector_template[None, :], (num_steps * n_arrows, 1)).astype(np.float32)
    all_colors = np.tile(color[None, :], (num_steps * n_arrows, 1))
    # Halved from 0.045 to match the shortened arrow length.
    all_radii = np.full(num_steps * n_arrows, 0.022, dtype=np.float32)

    indexes = [
        rr.TimeColumn("version", sequence=np.full(num_steps, version, dtype=np.int64)),
        rr.TimeColumn("step", sequence=global_steps),
        rr.TimeColumn("sim_time", timestamp=global_times),
    ]
    rr.send_columns(
        "world/wind",
        indexes=indexes,
        columns=rr.Arrows3D.columns(
            origins=all_origins,
            vectors=all_vectors,
            colors=all_colors,
            radii=all_radii,
        ).partition([n_arrows] * num_steps),
    )


def log_rollout_to_rerun(
    rr,
    raw_env: StateTrajTrackingEnv,
    rollout: dict[str, np.ndarray],
    version: int,
    *,
    global_step_offset: int = 0,
    drone_model_scale: float = 3.0,
    trail_steps: int = 60,
    trail_prefix: np.ndarray | None = None,
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    positions = rollout["p1"][:, 0, :]
    velocities = rollout["v1"][:, 0, :]
    command_actions = rollout["command_action"][:, 0, :]
    if "psi1" in rollout:  # acc level: heading-only triad, acc cmd vs lagged acc, heading turn
        psi = rollout["psi1"][:, 0]
        c, s, o, z = np.cos(psi), np.sin(psi), np.ones_like(psi), np.zeros_like(psi)
        rotations = np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], 1)
        omega_cmd_xyz, omega_feedback_xyz = command_actions[:, :3], rollout["a1"][:, 0, :]
        thrust_cmd = heading_command(0.0, command_actions[:, 3:5].T)
    else:
        rotations = rollout["R1"][:, 0, :, :]
        omega_cmd_xyz, omega_feedback_xyz = command_actions[:, 1:4], rollout["omega1"][:, 0, :]
        thrust_cmd = command_actions[:, 0]
    ref_traj = np.asarray(rollout.get("ref_traj", raw_env.ref_traj))
    init_idx = rollout["init_ref_idx"].astype(np.int64)[0]
    time_scale = float(np.asarray(rollout.get("time_scale", raw_env.init_time_scale)))
    dt = float(raw_env.dt)
    num_steps = positions.shape[0]
    color = rerun_version_color(version)
    global_steps = global_step_offset + np.arange(1, num_steps + 1, dtype=np.int64)
    global_times = global_steps.astype(np.float64) * dt

    rr.set_time("version", sequence=version)
    rr.log(
        "world/reference",
        rr.LineStrips3D(
            [np.asarray(rollout.get("ref_traj", raw_env.ref_traj))[:, TrajColumns.POS.slice]],
            colors=[[120, 120, 120]],
            radii=[0.015],
        ),
        static=True,
    )

    _log_wind_arrows_to_rerun(rr, raw_env, wind, version, global_steps, global_times)

    indexes = [
        rr.TimeColumn("version", sequence=np.full(num_steps, version, dtype=np.int64)),
        rr.TimeColumn("step", sequence=global_steps),
        rr.TimeColumn("sim_time", timestamp=global_times),
    ]

    # In-scene policy-version label rasterized to world-space geometry. Rerun
    # 0.31 has no font-size component for `Points3D.labels`, so labels render as
    # fixed-pixel billboards and are unreadable at typical zoom. We instead lay
    # the text down as a flat XY-plane glyph cloud (see _rasterize_label_points)
    # so the annotation zoom-scales with the rest of the scene.
    box_min = np.asarray(raw_env.world_box.min, dtype=np.float32)
    box_max = np.asarray(raw_env.world_box.max, dtype=np.float32)
    traj_z = float(np.nanmean(ref_traj[:, TrajColumns.POS.slice][:, 2]))
    label_anchor = np.array(
        [(box_min[0] + box_max[0]) / 2.0,
         (box_min[1] + box_max[1]) / 2.0,
         traj_z + 0.1],
        dtype=np.float32,
    )
    label_pts = _rasterize_label_points(
        f"policy v{version}  alpha={time_scale:.3f}", label_anchor
    )
    rgb = _LABEL_PALETTE[int(version) % len(_LABEL_PALETTE)]
    rgba = np.array([rgb[0], rgb[1], rgb[2], _LABEL_ALPHA], dtype=np.uint8)
    rr.set_time("version", sequence=version)
    rr.set_time("step", sequence=int(global_steps[0]))
    rr.set_time("sim_time", timestamp=float(global_times[0]))
    rr.log(
        "world/policy_version",
        rr.Points3D(
            positions=label_pts,
            colors=np.tile(rgba, (len(label_pts), 1)),
            radii=np.full(len(label_pts), _DOT_RADIUS, dtype=np.float32),
        ),
    )

    colors = np.tile(color[None, :], (num_steps, 1))
    rr.send_columns(
        "world/drone",
        indexes=indexes,
        columns=rr.Points3D.columns(
            positions=positions,
            radii=np.full(num_steps, 0.06, dtype=np.float32),
            colors=colors,
        ),
    )
    # RGB body-frame triad: three orthogonal sticks per step, anchored at the
    # drone's CoM, pointing along its body x/y/z columns of R. Replaces the
    # glTF Asset3D mesh, which Rerun's WASM web viewer can't reliably load
    # under common glTF compression extensions.
    axis_len = float(drone_model_scale) * 0.15
    body_axes_world = rotations * axis_len                     # [T, 3, 3]; columns = body x,y,z
    triad_origins = np.repeat(positions, 3, axis=0).astype(np.float32)
    triad_vectors = np.transpose(body_axes_world, (0, 2, 1)).reshape(-1, 3).astype(np.float32)
    triad_colors  = np.tile(np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8),
                            (num_steps, 1))
    triad_radii   = np.full(num_steps * 3, 0.015, dtype=np.float32)
    rr.send_columns(
        "world/drone_model",
        indexes=indexes,
        columns=rr.Arrows3D.columns(
            origins=triad_origins,
            vectors=triad_vectors,
            colors=triad_colors,
            radii=triad_radii,
        ).partition([3] * num_steps),
    )
    if trail_steps > 0:
        prefix = np.empty((0, 3), dtype=positions.dtype) if trail_prefix is None else np.asarray(trail_prefix)
        trail_source = np.concatenate([prefix, positions], axis=0)
        prefix_len = prefix.shape[0]
        trail_strips = []
        for i in range(num_steps):
            end = prefix_len + i + 1
            start = max(0, end - trail_steps)
            trail_strips.append(trail_source[start:end])
        rr.send_columns(
            "world/drone_trail",
            indexes=indexes,
            columns=rr.LineStrips3D.columns(
                strips=trail_strips,
                radii=np.full(num_steps, 0.025, dtype=np.float32),
                colors=colors,
            ),
        )

    speed = np.linalg.norm(velocities, axis=-1)
    if "time1" in rollout:
        time_abs = rollout["time1"][:, 0] + init_idx * dt
        cycle_duration = float(raw_env.T_raw) * time_scale
        ref_idx = np.floor(np.mod(time_abs, cycle_duration + 1e-6) / dt).astype(np.int64)
    else:
        ref_idx = init_idx + np.arange(num_steps) + 1
    ref_idx = np.clip(ref_idx, 0, ref_traj.shape[0] - 1)
    ref_positions = ref_traj[ref_idx, TrajColumns.POS.slice]
    tracking_error = np.linalg.norm(positions - ref_positions, axis=-1)

    rr.send_columns(
        "world/reference_target",
        indexes=indexes,
        columns=rr.Points3D.columns(
            positions=ref_positions,
            radii=np.full(num_steps, 0.04, dtype=np.float32),
            colors=np.tile(np.array([[255, 127, 14]], dtype=np.uint8), (num_steps, 1)),
        ),
    )

    rr.send_columns(
        "timeseries/speed/norm",
        indexes=indexes,
        columns=rr.Scalars.columns(scalars=speed),
    )
    rr.send_columns(
        "timeseries/tracking_error/norm",
        indexes=indexes,
        columns=rr.Scalars.columns(scalars=tracking_error),
    )
    for axis_idx, axis_name in enumerate(("x", "y", "z")):
        rr.send_columns(
            f"timeseries/omega/cmd_{axis_name}",
            indexes=indexes,
            columns=rr.Scalars.columns(scalars=omega_cmd_xyz[:, axis_idx]),
        )
        rr.send_columns(
            f"timeseries/omega/fdb_{axis_name}",
            indexes=indexes,
            columns=rr.Scalars.columns(scalars=omega_feedback_xyz[:, axis_idx]),
        )
    rr.send_columns(
        "timeseries/thrust/command",
        indexes=indexes,
        columns=rr.Scalars.columns(scalars=thrust_cmd),
    )
    rr.send_columns(
        "timeseries/time_scale/current",
        indexes=indexes,
        columns=rr.Scalars.columns(scalars=np.full(num_steps, time_scale, dtype=np.float32)),
    )

    rr.set_time("version", sequence=version)
    rr.set_time("step", sequence=int(global_steps[-1]))
    rr.set_time("sim_time", timestamp=float(global_times[-1]))
    keep = max(0, int(trail_steps) - 1)
    return positions[-keep:] if keep else np.empty((0, 3), dtype=positions.dtype)


def log_version_metrics_to_rerun(rr, row: dict[str, Any]) -> None:
    version = int(row["policy_version"])
    rr.set_time("version", sequence=version)
    lap_time = float(row["lap_time"])
    rmse = float(row["tracking_rmse"])
    time_scale = float(row.get("time_scale", np.nan))
    if np.isfinite(lap_time):
        rr.log("summary/lap_time/value", rr.Scalars(lap_time))
    rr.log("summary/rmse/value", rr.Scalars(rmse))
    if np.isfinite(time_scale):
        rr.log("summary/time_scale/value", rr.Scalars(time_scale))
    for key, path in (
        ("tracking_error_p95", "summary/tracking_error_p95/value"),
        ("tracking_error_max", "summary/tracking_error_max/value"),
        ("ats_grad", "summary/ats_grad/value"),
    ):
        value = float(row.get(key, np.nan))
        if np.isfinite(value):
            rr.log(path, rr.Scalars(value))
