"""Check an acc-level residual on flown chunks: tracking error per flight, and open-loop model error.

    python -m tools.residual_check track <exchange_dir> [--skip 2.0]
    python -m tools.residual_check model <residual_ckpt> <exchange_dir> [<exchange_dir> ...]

track: position / yaw error of the flown chunks against the --cfg reference and yaw target.
model: from every valid record, roll the point mass open loop with the recorded commands for 0.1 / 0.5 / 1.5 s
and compare p, v, heading with the flown ones; nominal model vs nominal + residual. Data from a flight the residual
was not fitted on gives the honest number.
"""
from __future__ import annotations

import argparse
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from lafr.modules.acc_residual_module import _OOD, _features, acc_residual
from lafr.objects import TrajColumns
from lafr.objects.point_mass import PointMassState, point_mass_rk4
from lafr.online_learning.cli import load_yaml
from lafr.online_learning.env_setup import find_reference_lap_time, make_raw_env, make_ref_args
from lafr.online_learning.sitl_bridge import valid_dt_mask
from lafr.online_learning.sitl_flight import heading_command, wrap

CFG = "lafr/cfg/online_charpi_acc.yaml"
HORIZONS = (5, 25, 75)  # steps of 20 ms: 0.1, 0.5, 1.5 s (1.5 s = the learner's forward_sim_time)


def chunks(exchange_dir):
    for path in sorted(Path(exchange_dir).glob("chunk_*.npz")):
        with np.load(path) as z:
            yield path, dict(z)


def track(exchange_dir, env, skip_s: float) -> dict:
    """Errors of every record flown after the first skip_s s of each engage (phase_t restarts at 0)."""
    errs, yaw_errs, speeds, alphas = [], [], [], set()
    for _, c in chunks(exchange_dir):
        alpha, phase = float(c["alpha"]), np.asarray(c["phase_t"], np.float64)
        ref = np.asarray(make_ref_args(env, alpha)[0])[:, TrajColumns.POS.slice]
        idx = np.floor(np.mod(phase, env.T_raw * alpha + 1e-6) / env.dt).astype(int).clip(0, len(ref) - 1)
        keep = phase >= skip_s
        R = np.asarray(c["R"])
        errs.append(np.linalg.norm(c["p"] - ref[idx], axis=-1)[keep])
        # target: nose along ENU +x (fixed), or toward env.yaw_point (centre / corner)
        tgt = 0.0 if env.yaw_point is None else np.arctan2(*(env.yaw_point[None] - c["p"][:, :2]).T[::-1])
        yaw_errs.append(np.abs(wrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]) - tgt))[keep])
        speeds.append(np.linalg.norm(c["v"], axis=-1)[keep])
        alphas.add(round(alpha, 3))
    e, y, s = (np.concatenate(x) for x in (errs, yaw_errs, speeds))
    lap = find_reference_lap_time(env, 0.05)  # s at alpha 1
    return {"alpha": sorted(alphas), "lap_s": [round(lap * a, 2) for a in sorted(alphas)],
            "seconds": round(len(e) * env.dt, 1), "rmse_m": float(np.sqrt(np.mean(e ** 2))),
            "p95_m": float(np.percentile(e, 95)), "max_m": float(e.max()),
            "yaw_mean_deg": float(np.degrees(y.mean())), "speed_max": float(s.max())}


def model_error(residual, exchange_dirs, env, stride: int = 5) -> dict:
    """Mean |p|, |v| and |heading| error after each horizon, nominal vs nominal + residual, over all valid windows."""
    k_a, k_psi, dt = env.k_a, env.k_psi, env.dt

    @functools.partial(jax.jit, static_argnums=(4,))
    def roll(s0, a_cmds, psi_heads, res, use_res):
        def body(s, u):
            a_cmd, head = u
            # The turn is relative to the heading at command time; with yaw_delay the setpoint sent n steps ago acts.
            psi_cmd, queue = env.yaw_setpoint_queue_step(s.psi_cmd_queue, heading_command(s.psi, head, jnp))
            fn = (lambda p, v, a, psi: acc_residual(res, p, v, a, psi, a_cmd, psi_cmd)) if use_res else None
            s = point_mass_rk4(s, a_cmd, psi_cmd, k_a, k_psi, dt, fn).replace(psi_cmd_queue=queue)
            return s, (s.p, s.v, s.psi)
        return jax.lax.scan(body, s0, (a_cmds, psi_heads))[1]

    H, n = max(HORIZONS), env.n_yaw_delay
    out = {name: {h: [] for h in HORIZONS} for name in ("nominal", "residual")}
    for d in exchange_dirs:
        for _, c in chunks(d):
            ok = valid_dt_mask(c["stamp"], dt=dt)
            p, v, a, u = (np.asarray(c[k], np.float32) for k in ("p", "v", "a", "applied"))
            R = np.asarray(c["R"])
            psi = np.arctan2(R[:, 1, 0], R[:, 0, 0]).astype(np.float32)
            sent = heading_command(psi, u[:, 3:5].T, np).astype(np.float32)  # yaw setpoint sent at each record
            for t0 in range(n, len(ok) - H + 1, stride):
                if not ok[t0 - n:t0 + H].all():
                    continue
                s0 = PointMassState(p=p[t0], v=v[t0], a=a[t0], psi=psi[t0], psi_cmd_queue=jnp.asarray(sent[t0 - n:t0]))
                for name, use in (("nominal", False), ("residual", True)):
                    pp, vv, yy = roll(s0, u[t0:t0 + H, :3], u[t0:t0 + H, 3:5], residual, use)
                    for h in HORIZONS:
                        out[name][h].append((float(np.linalg.norm(pp[h - 1] - p[t0 + h])),
                                             float(np.linalg.norm(vv[h - 1] - v[t0 + h])),
                                             float(np.degrees(abs(wrap(float(yy[h - 1]) - psi[t0 + h]))))))
    return {name: {f"{h * dt:.1f}s": np.mean(rows[h], axis=0).round(4).tolist() + [len(rows[h])]
                   for h in HORIZONS} for name, rows in out.items()}


def gate_stats(residual, exchange_dirs, env) -> dict:
    """OOD gate of the residual on every flown record: mean value and share of records with the gate > 0.5."""
    st, gates = residual["norm_stats"], []
    for d in exchange_dirs:
        for _, c in chunks(d):
            R, u = np.asarray(c["R"]), np.asarray(c["applied"], np.float64)
            psi = np.arctan2(R[:, 1, 0], R[:, 0, 0])
            sent = heading_command(psi, u[:, 3:5].T, np)
            act = np.concatenate([np.full(env.n_yaw_delay, sent[0]), sent])[:len(sent)]  # sent yaw_delay earlier
            x = _features(st["X_mean"], st["X_std"], c["v"], c["a"], psi, u[:, :3], act, np)
            ms = np.mean(x ** 2, axis=-1)
            gates.append(1.0 / (1.0 + np.exp(_OOD["input_dist_sharpness"] * (ms - _OOD["input_dist_threshold"]))))
    g = np.concatenate(gates)
    return {"gate_mean": round(float(g.mean()), 3), "gate_open_share": round(float((g > 0.5).mean()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("track", "model"))
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--cfg", default=CFG)
    ap.add_argument("--skip", type=float, default=2.0, help="track: seconds dropped after each engage")
    args = ap.parse_args()
    env = make_raw_env(load_yaml(Path(args.cfg)), high_fidelity=False, forward_residual=False, from_start=True,
                       max_steps=10)
    if args.mode == "track":
        for d in args.paths:
            print(d, track(d, env, args.skip))
    else:
        residual = ocp.PyTreeCheckpointer().restore(str(Path(args.paths[0]).resolve()))
        res = model_error(residual, args.paths[1:], env)
        print("OOD gate:", gate_stats(residual, args.paths[1:], env))
        print("horizon: [mean |p err| m, mean |v err| m/s, mean |yaw err| deg, windows]")
        for name, rows in res.items():
            print(f"  {name:9s}", rows)


if __name__ == "__main__":
    main()
