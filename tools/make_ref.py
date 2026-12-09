"""Write a periodic reference path as a polynomial file (the main_traj.txt format) for env.ref_file.

    python -m tools.make_ref <shape> <lap_s> lafr/objects/reference_traj_files/<name>.txt

Every shape starts at the hover point (0, 0, 1.2) ENU, where ttt leaves the drone, so fff engages without a jump;
fig8z starts at (0, 0, 1.1): fly it with takeoff_altitude:=1.1.
Set env.ref_file: <name>.txt and leave ref_size unset (coordinates are already ENU metres).
"""
from __future__ import annotations

import argparse
import math

import numpy as np

CENTRE = np.array([0.0, 0.0, 1.2])
DURATION_S = 100.0  # same length as main_traj.txt: many laps, no wrap within a flight
SEG_PER_LAP = 32

# Per axis, terms (amp m, harmonic k, phase rad) of sum amp * sin(k * theta + phase), theta = 2 pi t / lap
# (k = 0, phase pi / 2: a constant offset).
SHAPES = {
    # 4-petal rose r = 2.3 sin(2 theta): sharp turns at the petal tips, full speed through the centre.
    "rose": [[(1.15, 3, 0.0), (1.15, 1, 0.0)], [(1.15, 1, math.pi / 2), (-1.15, 3, math.pi / 2)], []],
    # Lissajous 3:2, 1.7 m half-width: self-crossing curve with turns in all directions.
    "lissajous": [[(1.7, 3, 0.0)], [(1.7, 2, 0.0)], []],
    # The room figure-8 (4 x 2 m along the 135 deg diagonal, Gerono), flat; and fig8z, tilted along its long axis
    # (z = 1.1 - 0.25 * position along that axis toward (-x, +y): 1.6 m at the (+x, -y) tip, 0.6 m at the (-x, +y)
    # tip, 1.1 m at the crossing) so a residual fitted on it sees vertical motion.
    "fig8": [[(-1.4142, 1, 0.0), (0.7071, 2, 0.0)], [(1.4142, 1, 0.0), (0.7071, 2, 0.0)], []],
    "fig8z": [[(-1.4142, 1, 0.0), (0.7071, 2, 0.0)], [(1.4142, 1, 0.0), (0.7071, 2, 0.0)],
              [(-0.1, 0, math.pi / 2), (-0.5, 1, 0.0)]],
    # Figure-8 standing in the x-z plane: 1.8 m half-width, +-0.5 m height (z 0.7 .. 1.7 m).
    "vert8": [[(1.8, 1, 0.0)], [], [(0.5, 2, 0.0)]],
}


def derivs(terms, w: float, t: float) -> np.ndarray:
    """(4,) position, velocity, acceleration, jerk of one axis at time t [s]."""
    return np.array([sum(a * (k * w) ** n * math.sin(k * w * t + ph + n * math.pi / 2) for a, k, ph in terms)
                     for n in range(4)])


def hermite7(d0: np.ndarray, d1: np.ndarray, h: float) -> np.ndarray:
    """(8,) coefficients, highest power first, of the degree-7 poly matching d0 at 0 and d1 at h (orders 0..3)."""
    rows, rhs = [], []
    for tau, d in ((0.0, d0), (h, d1)):
        for n in range(4):
            rows.append([math.perm(p, n) * tau ** (p - n) if p >= n else 0.0 for p in range(7, -1, -1)])
            rhs.append(d[n])
    return np.linalg.solve(np.array(rows), np.array(rhs))


def write(shape: str, lap: float, out: str) -> None:
    w, h = 2 * math.pi / lap, lap / SEG_PER_LAP
    n_seg = int(math.ceil(DURATION_S / h))
    with open(out, "w") as f:
        for i in range(n_seg):
            f.write(f"{h:.9g}\n")
            for ax in range(3):
                c = hermite7(derivs(SHAPES[shape][ax], w, i * h), derivs(SHAPES[shape][ax], w, (i + 1) * h), h)
                c[-1] += CENTRE[ax]
                f.write(" ".join(f"{x:.12g}" for x in c) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("shape", choices=sorted(SHAPES))
    ap.add_argument("lap_s", type=float, help="lap time [s] at time scale 1")
    ap.add_argument("out")
    a = ap.parse_args()
    write(a.shape, a.lap_s, a.out)


if __name__ == "__main__":
    main()
