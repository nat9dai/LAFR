"""File contract between the LAFR learner and the ROS flight node (lafr_node).

NumPy only, Python 3.10 compatible: the flight node loads this file by path with the
system ROS Python, without importing the lafr package (which pulls in JAX).

Frames: world ENU [m], body FLU. Actions: [collective thrust N, wx, wy, wz rad/s] (CTBR), or
[ax, ay, az m/s^2 (gravity excluded), two heading outputs] at the acc level (bundle.acc_lag set).
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class PolicyBundle:
    version: int
    weights: List[Tuple[np.ndarray, np.ndarray]]
    obs_low: np.ndarray
    obs_high: np.ndarray
    act_low: np.ndarray
    act_high: np.ndarray
    ref_pos: np.ndarray  # (N, 3) reference sampled at dt for this alpha
    ref_vel: np.ndarray  # (N, 3)
    alpha: float
    t_raw: float
    dt: float
    num_last_actions: int
    chunk_steps: int  # learner collect_steps; a chunk holds chunk_steps + 1 records
    thrust_curve: np.ndarray  # thrust [N] = a eta^2 + b eta + c
    hover_action: np.ndarray  # (4,) action that fills the history on engage, as env.reset
    acc_lag: Optional[np.ndarray] = None  # (3,) acc lag rates [1/s]; set = acc-level bundle
    yaw_point: Optional[np.ndarray] = None  # (2,) ENU xy the nose points at (yaw_target centre/corner); None = +x


def _atomic_savez(path: Path, **arrays) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def save_bundle(exchange_dir, bundle: PolicyBundle) -> Path:
    path = Path(exchange_dir) / f"policy_v{bundle.version:03d}.npz"
    layers = {}
    for i, (w, b) in enumerate(bundle.weights):
        layers[f"W{i}"], layers[f"b{i}"] = w, b
    scalars = {k: np.asarray(getattr(bundle, k)) for k in
               ("version", "alpha", "t_raw", "dt", "num_last_actions", "chunk_steps")}
    arrays = {k: np.asarray(getattr(bundle, k)) for k in
              ("obs_low", "obs_high", "act_low", "act_high", "ref_pos", "ref_vel", "thrust_curve",
               "hover_action")}
    arrays.update({k: np.asarray(getattr(bundle, k)) for k in ("acc_lag", "yaw_point")
                   if getattr(bundle, k) is not None})
    _atomic_savez(path, n_layers=np.asarray(len(bundle.weights)), **layers, **scalars, **arrays)
    return path


def load_bundle(path) -> PolicyBundle:
    with np.load(path) as z:
        n = int(z["n_layers"])
        return PolicyBundle(
            version=int(z["version"]),
            weights=[(z[f"W{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)) for i in range(n)],
            obs_low=z["obs_low"], obs_high=z["obs_high"], act_low=z["act_low"], act_high=z["act_high"],
            ref_pos=z["ref_pos"], ref_vel=z["ref_vel"], alpha=float(z["alpha"]), t_raw=float(z["t_raw"]),
            dt=float(z["dt"]), num_last_actions=int(z["num_last_actions"]), chunk_steps=int(z["chunk_steps"]),
            thrust_curve=z["thrust_curve"], hover_action=z["hover_action"],
            acc_lag=z["acc_lag"] if "acc_lag" in z.files else None,
            yaw_point=z["yaw_point"] if "yaw_point" in z.files else None,
        )


def latest_bundle_path(exchange_dir) -> Optional[Path]:
    paths = list(Path(exchange_dir).glob("policy_v*.npz")) if Path(exchange_dir).is_dir() else []
    return max(paths, key=lambda p: int(p.stem[len("policy_v"):]), default=None)


def build_obs(p, R, v, last_actions, ref_pos_k, ref_vel_k, heading_obs=None) -> np.ndarray:
    """Obs, same layout as StateTrajTrackingEnv._get_obs (26-dim); heading_obs (4,) replaces the
    rotation columns at the acc level (AccTrackingEnv)."""
    rot = np.asarray(R)[:, 0:2].T.reshape(-1) if heading_obs is None else heading_obs
    return np.concatenate([p, rot, v, np.asarray(last_actions).reshape(-1),
                           ref_pos_k, ref_vel_k]).astype(np.float64)


YAW_GATE_M = 0.5  # inside this horizontal distance to the look-at point, its yaw target fades out


def heading(R) -> float:
    """ENU yaw [rad] of the body x axis; R: (3, 3) body FLU -> world ENU."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap(x, xp=np):
    return xp.arctan2(xp.sin(x), xp.cos(x))


def yaw_target_dir(p, point, xp=np):
    """Unit level direction (2,) the nose should point along and the yaw-cost gate in [0, 1].

    point None: ENU +x, gate 1. Else toward point (2,), gate clip(d / 0.5 m, 0, 1) at horizontal
    distance d; at d = 0 the direction is +x and the gate 0.
    """
    if point is None:
        return xp.array([1.0, 0.0]), 1.0
    d = xp.asarray(point) - p[:2]
    th = xp.arctan2(d[1], d[0])  # not d / |d|: that gave NaN in fused GPU code
    return xp.stack([xp.cos(th), xp.sin(th)]), xp.clip(xp.sqrt(d[0] * d[0] + d[1] * d[1]) / YAW_GATE_M, 0.0, 1.0)


def heading_command(psi, head, xp=np):
    """Yaw setpoint [rad] from the two heading outputs, turned relative to the current heading psi
    (as diff_nav's learned_heading), so a zero head holds the heading.

    The outputs are squashed so the turn stays below 79 deg: raw, atan2(h1, 1 + h0) flips sign for tiny
    output changes once 1 + h0 <= 0, and online BPTT walked into that region and spun the nose.
    """
    return wrap(psi + xp.arctan2(xp.tanh(head[1]), 1.0 + 0.8 * xp.tanh(head[0])), xp)


def heading_obs(p, R, yaw_point) -> np.ndarray:
    """(4,) [cos, sin] of the heading and of the yaw target, as AccTrackingEnv._rot_obs."""
    psi = heading(R)
    t, _ = yaw_target_dir(np.asarray(p, dtype=np.float64), yaw_point)
    return np.array([np.cos(psi), np.sin(psi), t[0], t[1]])


def bundle_obs(b: "PolicyBundle", p, R, v, last_actions, k: int, vel_scale: float = 1.0) -> np.ndarray:
    """Policy obs at reference row k (reference velocity scaled by the soft-start clock rate)."""
    h = None if b.acc_lag is None else heading_obs(p, R, b.yaw_point)
    return build_obs(p, R, v, last_actions, b.ref_pos[k], vel_scale * b.ref_vel[k], h)


def lag_step(a, u, rate, dt: float) -> np.ndarray:
    """Exact first-order lag of a toward command u over dt [s] at rate [1/s]."""
    return u + (np.asarray(a) - u) * np.exp(-np.asarray(rate) * dt)


def normalize_obs(obs, low, high) -> np.ndarray:
    return 2.0 * (obs - low) / (high - low) - 1.0


def mlp_forward(weights, x) -> np.ndarray:
    for w, b in weights[:-1]:
        x = np.maximum(x @ w + b, 0.0)
    w, b = weights[-1]
    return x @ w + b


def ref_index(phase_t: float, alpha: float, t_raw: float, dt: float, n: int) -> int:
    """Reference row for phase time phase_t [s]; mirrors StateTrajTrackingEnv._get_ref_info."""
    cycle = t_raw * alpha
    k = int((phase_t % (cycle + 1e-6)) / dt)
    return min(max(k, 0), max(min(int(cycle / dt) - 1, n - 1), 0))


def remap_phase(phase_t: float, alpha_old: float, alpha_new: float, t_raw: float) -> float:
    """Keep the raw path phase continuous across an alpha change (as remap_state_reference_phase)."""
    raw = (phase_t % (t_raw * alpha_old + 1e-6)) / alpha_old
    return (raw % t_raw) * alpha_new


def clip_action(bundle: PolicyBundle, raw) -> np.ndarray:
    """Clip to the action bounds; a non-finite output is returned as is so abort_reason fires."""
    raw = np.asarray(raw, dtype=np.float64)
    return np.clip(raw, bundle.act_low, bundle.act_high) if np.all(np.isfinite(raw)) else raw


def flight_data_present(exchange_dir) -> bool:
    """True if the dir already holds flown chunks, i.e. it belongs to an earlier run."""
    return Path(exchange_dir).is_dir() and any(Path(exchange_dir).glob("chunk_*.npz"))


def policy_action(bundle: PolicyBundle, p, R, v, last_actions, phase_t: float) -> np.ndarray:
    k = ref_index(phase_t, bundle.alpha, bundle.t_raw, bundle.dt, len(bundle.ref_pos))
    obs = bundle_obs(bundle, p, R, v, last_actions, k)
    x = normalize_obs(obs, bundle.obs_low, bundle.obs_high)
    return clip_action(bundle, mlp_forward(bundle.weights, x))


def act_due(stamp_us: int, next_us: Optional[int], period_us: int) -> Tuple[bool, int]:
    """Act on a fixed PX4-time schedule: (act now?, next target). On the 8 ms SITL EKF grid a
    20 ms period gives 24/16 ms steps that average 20 ms; resyncs after a gap of one period."""
    if next_us is None or stamp_us - next_us >= period_us:
        return True, stamp_us + period_us
    if stamp_us >= next_us:
        return True, next_us + period_us
    return False, next_us


def soft_start_rate(t: float, ramp_s: float) -> float:
    """Reference clock rate after engage: 0 -> 1 over ramp_s [s] (raised cosine), then 1.

    The figure-8 never stops, so starting it at full speed from hover makes the policy slam the
    rate limits; slowing its clock (phase += rate * dt, ref velocity * rate) eases the drone in.
    """
    if ramp_s <= 0.0 or t >= ramp_s:
        return 1.0
    return 0.5 * (1.0 - float(np.cos(np.pi * max(t, 0.0) / ramp_s)))


def level_command(R, v, hover_thrust: float, k_att: float = 6.0, k_vz: float = 2.0,
                  rate_max: float = 6.0) -> np.ndarray:
    """Recovery action [thrust N, wx, wy, wz rad/s]: roll/pitch back to level, no yaw rate, hold altitude.

    R: (3, 3) body FLU -> world ENU. v: (3,) world velocity [m/s]. A 45 deg tilt levels in ~0.5 s.
    """
    R = np.asarray(R, dtype=np.float64)
    z_b = R[:, 2]
    axis = np.cross(z_b, [0.0, 0.0, 1.0])  # world axis that turns body z up
    tilt = float(np.arctan2(np.linalg.norm(axis), z_b[2]))
    w = np.zeros(3)
    if tilt > 1e-9:
        w = np.clip(k_att * tilt * (R.T @ axis) / np.linalg.norm(axis), -rate_max, rate_max)
    w[2] = 0.0
    thrust = hover_thrust * (1.0 - k_vz * float(v[2]) / 9.81) / max(z_b[2], 0.5)
    return np.array([thrust, w[0], w[1], w[2]])


def throttle_to_thrust(eta: float, curve) -> float:
    a, b, c = curve
    return float(a * eta * eta + b * eta + c)


def thrust_to_throttle(thrust: float, curve, eta_min: float = 0.15, eta_max: float = 0.80) -> float:
    """PX4 normalized throttle for a collective thrust [N], clipped to [eta_min, eta_max]."""
    a, b, c = curve
    disc = b * b - 4.0 * a * (c - thrust)
    if disc < 0.0:
        return eta_min
    eta = (-b + np.sqrt(disc)) / (2.0 * a)
    return float(min(max(eta, eta_min), eta_max))


def abort_reason(p, ref_p, action, box_xy: float = 2.5, z_min: float = 0.3, z_max: float = 2.5,
                 max_err: float = 1.0) -> Optional[str]:
    """Why the flight must stop now, or None."""
    p = np.asarray(p, dtype=np.float64)
    if not (np.all(np.isfinite(action)) and np.all(np.isfinite(p))):
        return "non-finite state or action"
    if abs(p[0]) > box_xy or abs(p[1]) > box_xy:
        return "left the abort box |x|,|y| <= %.2f m at p=%s" % (box_xy, np.round(p, 2))
    if not z_min <= p[2] <= z_max:
        return "altitude %.2f m outside [%.2f, %.2f]" % (p[2], z_min, z_max)
    err = float(np.linalg.norm(p - np.asarray(ref_p)))
    if err > max_err:
        return "tracking error %.2f m > %.2f m" % (err, max_err)
    return None


class FlightRecorder:
    """Writes chunk_XXXXX.npz every chunk_steps + 1 records (neighbours share the boundary record).

    A policy-version or alpha switch, a disengage (close) or an abort flushes the open records
    as chunk_XXXXX_partial.npz: still data for the final residual fit, never an iteration rollout.
    The acc level also records `a`, the node's estimate of the lagged acceleration.
    """

    KEYS = ("stamp", "phase_t", "p", "R", "v", "omega", "last_actions", "command", "applied")

    def __init__(self, exchange_dir, chunk_steps: int):
        self.dir = Path(exchange_dir)
        self.chunk_steps = int(chunk_steps)
        self.seq = 0
        self.buf = []
        self.tag = None

    def append(self, stamp, phase_t, p, R, v, omega, last_actions, command, applied, version, alpha, a=None):
        tag = (int(version), float(alpha))
        if self.buf and tag != self.tag:
            self.close("policy switch")
        self.tag = tag
        self.buf.append((stamp, phase_t, p, R, v, omega, last_actions, command, applied)
                        + (() if a is None else (a,)))
        if len(self.buf) == self.chunk_steps + 1:
            self._write("chunk_%05d.npz" % self.seq)
            self.buf = self.buf[-1:]

    def close(self, reason: str = "") -> None:
        if len(self.buf) >= 2:
            self._write("chunk_%05d_partial.npz" % self.seq)
        self.buf = []

    def abort(self, reason: str, version: int, alpha: float) -> None:
        seq = self.seq
        self.close(reason)
        info = {"version": int(version), "alpha": float(alpha), "reason": reason}
        tmp = self.dir / ("abort_%05d.json.tmp" % seq)
        tmp.write_text(json.dumps(info))
        os.replace(tmp, self.dir / ("abort_%05d.json" % seq))

    def _write(self, name: str) -> None:
        cols = {k: np.asarray(c, dtype=np.float64) for k, c in zip(self.KEYS + ("a",), zip(*self.buf))}
        _atomic_savez(self.dir / name, version=np.asarray(self.tag[0]), alpha=np.asarray(self.tag[1]), **cols)
        self.seq += 1
