"""Find stops in PX4 EKF2 external-vision (mocap) fusion in a .ulg log, and the position jumps they cause.

    python3 tools/ev_fusion_gaps.py <log.ulg> [<log.ulg> ...]      (needs pyulog: pip install pyulog)

A stop: no vision sample fused for > 0.1 s (estimator_aid_src_ev_pos). The EKF then dead-reckons on the IMU and,
when fusion resumes, resets its position to the vision pose: a jump in vehicle_local_position with smooth velocity.
In SITL (2026-12-09) this came from vision samples sitting a few ms too new for the EKF's fusion horizon (8 ms EKF
steps, vision every 8 ms, EKF2_EV_DELAY 0): every buffered sample was overwritten before it could be fused.
EKF2_EV_DELAY set to the true vision latency adds that margin back.
"""
import sys

import numpy as np
from pyulog import ULog

TOPICS = ["estimator_aid_src_ev_pos", "vehicle_local_position", "vehicle_local_position_groundtruth", "vehicle_status"]


def main() -> None:
    for path in sys.argv[1:]:
        u = ULog(path, TOPICS)
        d = {}
        for x in u.data_list:
            d.setdefault(x.name, x.data)
        p = u.initial_parameters
        print(f"== {path}\n   EKF2_EV_DELAY {p.get('EKF2_EV_DELAY')} ms, EKF2_PREDICT_US {p.get('EKF2_PREDICT_US')}, "
              f"EKF2_DELAY_MAX {p.get('EKF2_DELAY_MAX')} ms, IMU_INTEG_RATE {p.get('IMU_INTEG_RATE')} Hz")
        if "estimator_aid_src_ev_pos" not in d:
            print("   no vision aid-source data in this log")
            continue
        ev = d["estimator_aid_src_ev_pos"]
        te = ev["timestamp_sample"] / 1e6
        lp = d["vehicle_local_position"]
        tl = lp["timestamp"] / 1e6
        st = d.get("vehicle_status")
        gt = d.get("vehicle_local_position_groundtruth")
        gaps = np.flatnonzero(np.diff(te) > 0.1)
        print(f"   vision fused {len(te) / (te[-1] - te[0]):.0f} Hz; stops > 0.1 s: {len(gaps)}, "
              f"total {np.diff(te)[gaps].sum():.1f} s of {te[-1] - te[0]:.0f} s")
        for k in sorted(gaps, key=lambda k: te[k] - te[k + 1])[:10]:
            a, b = te[k], te[k + 1]
            i, i1 = np.searchsorted(tl, b), np.searchsorted(tl, b + 0.5)  # the reset lands within 0.5 s of resuming
            steps = np.linalg.norm(np.diff(np.stack([lp["x"], lp["y"], lp["z"]], 1)[i - 1:i1 + 1], axis=0), axis=1)
            jump = steps.max() if len(steps) else 0.0
            armed = "?" if st is None else bool(st["arming_state"][max(np.searchsorted(st["timestamp"] / 1e6, a) - 1, 0)] == 2)
            line = (f"   {a:8.2f} s  stop {b - a:5.2f} s  armed {armed}  "
                    f"speed {np.hypot(lp['vx'][i], lp['vy'][i]):.1f} m/s  position jump on resume {jump:.2f} m")
            if gt is not None:
                tg = gt["timestamp"] / 1e6
                j = min(np.searchsorted(tg, b), len(tg) - 1)
                line += f"  (EKF - truth before resume {np.linalg.norm([lp['x'][i-1] - gt['x'][j], lp['y'][i-1] - gt['y'][j], lp['z'][i-1] - gt['z'][j]]):.2f} m)"
            print(line)


if __name__ == "__main__":
    main()
