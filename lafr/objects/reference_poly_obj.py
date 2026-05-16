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
