"""Learner side of the SITL file exchange: publish policy bundles, turn flown chunks into rollouts."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from lafr import LAFR_PATH
from lafr.envs.state_traj_tracking_env import EnvState, StateTrajTrackingEnv
from lafr.envs.acc_tracking_env import AccTrackingEnv
from lafr.objects import TrajColumns
from lafr.objects.point_mass import PointMassState
from lafr.online_learning.env_setup import make_ref_args
from lafr.online_learning.sitl_flight import PolicyBundle, heading_command
from lafr.online_learning.tui import CONSOLE


def prepare_exchange_dir(path: str | None) -> Path:
    """Create the run's exchange dir; refuse a used one so old bundles/chunks never mix in."""
    if path is None:
        raise SystemExit("--plant sitl needs --exchange-dir (an empty directory shared with lafr_node)")
    ex = Path(path).expanduser()
    if ex.exists() and any(ex.iterdir()):
        raise SystemExit(f"exchange dir {ex} is not empty (one run per directory); pass a new --exchange-dir")
    ex.mkdir(parents=True, exist_ok=True)
    return ex


def load_thrust_curve(drone_name: str) -> list[float]:
    path = Path(LAFR_PATH) / "objects" / "quadrotor_files" / f"{drone_name}.yaml"
    curve = yaml.safe_load(path.read_text()).get("thrust_curve")
    if curve is None:
        raise SystemExit(f"{path} has no thrust_curve; --plant sitl needs it to command PX4 throttle")
    return [float(c) for c in curve]


def make_bundle(version: int, params: Any, raw_env: StateTrajTrackingEnv, alpha: float, thrust_curve,
                chunk_steps: int = 250) -> PolicyBundle:
    layers = params["params"]
    weights = [(np.asarray(layers[f"Dense_{i}"]["kernel"]), np.asarray(layers[f"Dense_{i}"]["bias"]))
               for i in range(len(layers))]
    ref = np.asarray(make_ref_args(raw_env, alpha)[0])
    acc = isinstance(raw_env, AccTrackingEnv)
    return PolicyBundle(
        version=int(version), weights=weights,
        obs_low=np.asarray(raw_env.observation_space.low), obs_high=np.asarray(raw_env.observation_space.high),
        act_low=np.asarray(raw_env.action_space.low), act_high=np.asarray(raw_env.action_space.high),
        ref_pos=ref[:, TrajColumns.POS.slice], ref_vel=ref[:, TrajColumns.VEL.slice],
        alpha=float(alpha), t_raw=float(raw_env.T_raw), dt=float(raw_env.dt),
        num_last_actions=int(raw_env.num_last_actions), chunk_steps=int(chunk_steps),
        thrust_curve=np.asarray(thrust_curve, dtype=np.float64),
        hover_action=np.asarray(raw_env.hovering_action),
        acc_lag=np.asarray(raw_env.k_a, dtype=np.float64) if acc else None,
        yaw_point=None if not acc or raw_env.yaw_point is None else np.asarray(raw_env.yaw_point, np.float64),
    )


def valid_dt_mask(stamp: np.ndarray, dt: float = 0.02) -> np.ndarray:
    """(K-1,) False for odometry gaps and duplicates; normal 16/24 ms steps on an 8 ms EKF grid pass."""
    steps = np.diff(np.asarray(stamp))
    return (steps >= 0.5 * dt) & (steps <= 1.5 * dt)


def chunk_to_rollout(chunk: dict, raw_env: StateTrajTrackingEnv) -> dict[str, Any]:
    """K flown records -> the H = K - 1 step rollout dict rollout_real_world returns (num_envs = 1)."""
    f32 = lambda x: np.asarray(x, dtype=np.float32)
    p, R, v, omega = f32(chunk["p"]), f32(chunk["R"]), f32(chunk["v"]), f32(chunk["omega"])
    phase, last, alpha = f32(chunk["phase_t"]), f32(chunk["last_actions"]), float(chunk["alpha"])
    H = p.shape[0] - 1
    env1 = lambda x: np.asarray(x)[:, None]

    if isinstance(raw_env, AccTrackingEnv):
        psi, a = np.arctan2(R[:, 1, 0], R[:, 0, 0]), f32(chunk["a"])
        # Yaw setpoints in flight at each record (yaw_delay): the n sent before it, padded at the chunk start
        # with its first setpoint (the earlier ones are in the previous chunk).
        n = raw_env.n_yaw_delay
        sent = f32(heading_command(psi[:H], f32(chunk["applied"])[:H, 3:5].T))
        padded = np.concatenate([np.full(n, sent[0], np.float32), sent])
        queue = np.stack([padded[k:k + n] for k in range(H)]) if n else np.zeros((H, 0), np.float32)
        quad = PointMassState(p=jnp.asarray(p[:H]), v=jnp.asarray(v[:H]), a=jnp.asarray(a[:H]),
                              psi=jnp.asarray(psi[:H]), psi_cmd_queue=jnp.asarray(queue))
        level = {"a0": env1(a[:H]), "a1": env1(a[1:]), "psi0": env1(psi[:H]), "psi1": env1(psi[1:])}
        if n:
            level["psi_act0"] = env1(queue[:, 0])
    else:
        # Raw uint32 dr_key like env.reset: ATS takes jvp through the state, and typed keys break it.
        quad = jax.vmap(lambda p_, R_, v_, w_: raw_env.quadrotor.create_state(
            p=p_, R=R_, v=v_, omega=w_, dr_key=jax.random.PRNGKey(0)))(p[:H], R[:H], v[:H], omega[:H])
        level = {"R0": env1(R[:H]), "R1": env1(R[1:]), "omega1": env1(omega[1:])}
    state_pre = EnvState(
        time=jnp.asarray(phase[:H]), step_idx=jnp.zeros(H, jnp.int32), quadrotor_state=quad,
        last_actions=jnp.asarray(last[:H]), init_ref_traj_idx=jnp.zeros(H, jnp.int32),
        dr_force=jnp.zeros((H, 3), jnp.float32),
    )
    return {
        **level, "p0": env1(p[:H]), "v0": env1(v[:H]), "time0": env1(phase[:H]),
        "init_ref_idx0": np.zeros((H, 1), np.int32), "last_actions0": env1(last[:H]),
        "time1": env1(phase[1:]), "applied_action": env1(f32(chunk["applied"])[:H]),
        "p1": env1(p[1:]), "v1": env1(v[1:]),
        "command_action": env1(f32(chunk["command"])[:H]), "reward": np.zeros((H, 1), np.float32),
        "state_pre_seq": jax.tree_util.tree_map(lambda x: x[:, None], state_pre),
        "init_ref_idx": np.zeros(1, np.int32),
        "ref_traj": np.asarray(make_ref_args(raw_env, alpha)[0]),
        "time_scale": np.asarray(alpha, dtype=np.float32),
        "dt_mask": valid_dt_mask(chunk["stamp"], dt=float(raw_env.dt)),
        "dt_seq": env1(np.diff(np.asarray(chunk["stamp"], dtype=np.float64))),
    }


def is_aborted(exchange_dir: Path, version: int) -> bool:
    return any(json.loads(p.read_text())["version"] == version for p in exchange_dir.glob("abort_*.json"))


def wait_for_sitl_rollout(exchange_dir, raw_env: StateTrajTrackingEnv, version: int, alpha: float, *,
                          poll_s: float = 0.2, log_every_s: float = 10.0,
                          min_valid: float = 0.9) -> dict[str, Any] | None:
    """Block until a complete chunk flown by bundle `version` at `alpha` exists and return it as a
    rollout (newest one first); None if the flight node aborted that version."""
    exchange_dir = Path(exchange_dir)
    start = last_log = time.monotonic()
    skipped: set[Path] = set()
    while True:
        if is_aborted(exchange_dir, version):
            return None
        chunks = sorted(p for p in exchange_dir.glob("chunk_*.npz") if not p.stem.endswith("_partial"))
        for path in reversed(chunks):
            with np.load(path) as z:
                if int(z["version"]) != version or abs(float(z["alpha"]) - alpha) >= 1e-6:
                    continue
                ok = valid_dt_mask(z["stamp"], dt=float(raw_env.dt))
                if ok.mean() >= min_valid:
                    return chunk_to_rollout(dict(z), raw_env)
            if path not in skipped:
                skipped.add(path)
                CONSOLE.print(f"  [yellow]skip {path.name}[/yellow]: only {ok.mean():.0%} of its steps have a "
                              f"valid PX4 dt (odometry gaps?)")
        if time.monotonic() - last_log >= log_every_s:
            last_log = time.monotonic()
            CONSOLE.print(f"  waiting {last_log - start:.0f}s for a chunk flown by policy v{version} "
                          f"(alpha={alpha:.3f}) in {exchange_dir} -- is the drone engaged (fff)?")
        time.sleep(poll_s)
