from typing import Optional

import jax.numpy as jnp
import numpy as np

from lafr.objects.reference_poly_base import ReferencePolyTrajBase


class ReferencePolyTraj(ReferencePolyTrajBase):
    """User-friendly Python wrapper: parses the .txt reference format used by
    the dataset, then freezes into the pure-JAX `ReferencePolyTrajBase`."""

    @classmethod
    def from_txt(cls, path: str,
                 dt: Optional[float] = None,
                 init_time_scale: Optional[float] = None) -> "ReferencePolyTraj":
        durations = []
        coef_list = []

        with open(path, "r") as f:
            raw = [ln.strip() for ln in f.readlines() if ln.strip()]

        idx = 0
        N = len(raw)

        while idx < N:
            duration = float(raw[idx].split()[0])
            durations.append(duration)
            idx += 1

            block = []
            for _ in range(3):
                row = [float(x) for x in raw[idx].split()]
                block.append(row)
                idx += 1

            block = np.array(block).T  # [3,K] -> [K,3]
            coef_list.append(block)

        coef_arr = jnp.array(np.stack(coef_list, axis=0))
        durations = jnp.array(durations)

        degree = coef_arr.shape[1] - 1
        num_segments = coef_arr.shape[0]
        duration_raw = float(np.sum(durations))
        time_scale = init_time_scale if init_time_scale is not None else 1.0
        max_points = (duration_raw * time_scale) / dt if dt is not None else 1000
        max_points = int(np.ceil(max_points))

        print(f"Loaded reference trajectory: {path}")
        print(f"  Segments: {num_segments}")
        print(f"  Degree  : {degree}")
        print(f"  Duration: {duration_raw:.3f}s")
        print(f"  Max points (dt={dt}): {max_points}")

        return cls(
            poly_coef=coef_arr,
            durations=durations,
            time_scale=time_scale,
            num_segments=num_segments,
            degree=degree,
            duration_raw=duration_raw,
            ref_traj=None,
            max_points=max_points,
        )

    def transformed(self, size, yaw_deg: float, center, dt: float) -> "ReferencePolyTraj":
        """Rescale the path's xy bounding box to ``size`` [m], rotate it by ``yaw_deg`` about z and
        move the box centre to ``center`` [m]. Timing is unchanged."""
        pos = np.asarray(self.precompute(dt)[0].ref_traj)[:, 1:4]
        lo, hi = pos.min(0), pos.max(0)
        c, s = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
        A = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag(
            [size[0] / (hi[0] - lo[0]), size[1] / (hi[1] - lo[1]), 1.0])
        coef = np.asarray(self.poly_coef) @ A.T  # positions are linear in the coefficients
        coef[:, -1, :] += np.asarray(center) - A @ ((lo + hi) / 2)  # last row = constant term
        return type(self)(
            poly_coef=jnp.asarray(coef),
            durations=self.durations,
            time_scale=self.time_scale,
            num_segments=self.num_segments,
            degree=self.degree,
            duration_raw=self.duration_raw,
            ref_traj=None,
            max_points=self.max_points,
        )
