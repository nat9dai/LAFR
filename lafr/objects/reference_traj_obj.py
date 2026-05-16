from enum import Enum
from typing import Union

import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np

from lafr.objects.reference_paths import (
    CIRCLE_CSV,
    CIRCLE_SMALL_CSV,
    FIG8_BERNOULLI_CSV,
    FIG8_CSV,
    FIG8_GERONO_CSV,
    LINE_CSV,
    LISSAJOUS_CSV,
    MANUAL_CIRCLE_CSV,
    MANUAL_LINE_CSV,
    MANUAL_SPIRAL_CSV,
    SPHERE_CSV,
    SPIRAL_CSV,
    VERT_FIG8_CSV,
    VERT_FIG8_GERONO_CSV,
)


class RefTrajNames(Enum):
    MANUAL_LINE = "manual_line"
    MANUAL_CIRCLE = "manual_circle"
    MANUAL_SPIRAL = "manual_spiral"

    CIRCLE_SMALL = "circle_small"
    SPHERE = "sphere"
    SPIRAL = "spiral"
    LINE = "line"
    FIG8_GERONO = "fig8_gerono"
    FIG8_BERNOULLI = "fig8_bernoulli"
    VERT_FIG8_GERONO = "vert_fig8_gerono"
    LISSAJOUS = "lissajous"

    # the following are smoother than their above counterparts, and also shorter
    CIRCLE = "circle"           # this is only shorter, exact same as CIRCLE_SMALL
    FIG8 = "fig8"
    VERT_FIG8 = "vert_fig8"



@jdc.pytree_dataclass
class ReferenceTraj:
    """
    Represents a reference trajectory.
    Use `from_name` to load a predefined reference trajectory or
    `from_csv` to load a reference trajectory from a csv file.

    >>> ref_traj_obj = ReferenceTraj.from_name("circle")
    """

    ref_traj: jnp.array
    num_waypoints: int
    pos_bounds: jnp.array
    vel_bounds: jnp.array

    @classmethod
    def from_name(cls, name: Union[str, RefTrajNames]) -> "ReferenceTraj":

        if isinstance(name, RefTrajNames):
            name = name.value

        if name == RefTrajNames.MANUAL_LINE.value:
            return ReferenceTraj.from_csv(MANUAL_LINE_CSV)
        elif name == RefTrajNames.MANUAL_CIRCLE.value:
            return ReferenceTraj.from_csv(MANUAL_CIRCLE_CSV)
        elif name == RefTrajNames.MANUAL_SPIRAL.value:
            return ReferenceTraj.from_csv(MANUAL_SPIRAL_CSV)
        
        elif name == RefTrajNames.CIRCLE_SMALL.value:
            return ReferenceTraj.from_csv(CIRCLE_SMALL_CSV)
        elif name == RefTrajNames.SPHERE.value:
            return ReferenceTraj.from_csv(SPHERE_CSV)
        elif name == RefTrajNames.SPIRAL.value:
            return ReferenceTraj.from_csv(SPIRAL_CSV)
        elif name == RefTrajNames.LINE.value:
            return ReferenceTraj.from_csv(LINE_CSV)
        elif name == RefTrajNames.FIG8_GERONO.value:
            return ReferenceTraj.from_csv(FIG8_GERONO_CSV)
        elif name == RefTrajNames.FIG8_BERNOULLI.value:
            return ReferenceTraj.from_csv(FIG8_BERNOULLI_CSV)
        elif name == RefTrajNames.VERT_FIG8_GERONO.value:
            return ReferenceTraj.from_csv(VERT_FIG8_GERONO_CSV)
        elif name == RefTrajNames.LISSAJOUS.value:
            return ReferenceTraj.from_csv(LISSAJOUS_CSV)
        
        elif name == RefTrajNames.CIRCLE.value:
            return ReferenceTraj.from_csv(CIRCLE_CSV)
        elif name == RefTrajNames.FIG8.value:
            return ReferenceTraj.from_csv(FIG8_CSV)
        elif name == RefTrajNames.VERT_FIG8.value:
            return ReferenceTraj.from_csv(VERT_FIG8_CSV)
        else:
            raise ValueError(f"Unknown track name: {name}")

    @classmethod
    def from_csv(cls, path: str) -> "ReferenceTraj":

        ref_traj = jnp.array(np.loadtxt(path))
        assert ref_traj.shape[1] == 30, f"Expected 30 columns in trajectory, got {ref_traj.shape[1]}"
        num_waypoints = ref_traj.shape[0]

        # compute position and velocity bounds
        pos_bounds = jnp.array([
            jnp.min(ref_traj[:, TrajColumns.POS.slice], axis=0),
            jnp.max(ref_traj[:, TrajColumns.POS.slice], axis=0)
        ])
        vel_bounds = jnp.array([
            jnp.min(ref_traj[:, TrajColumns.VEL.slice], axis=0),
            jnp.max(ref_traj[:, TrajColumns.VEL.slice], axis=0)
        ])

        # noinspection PyArgumentList
        return cls(
            ref_traj,
            num_waypoints,
            pos_bounds,
            vel_bounds
        )



class TrajColumns(Enum):
    TIME = (0, 1)
    POS = (1, 4)
    QUAT = (4, 8)                   # !!! CONVENTION: [w, x, y, z]
    VEL = (8, 11)
    OMEGA = (11, 14)
    ACC = (14, 17)
    ALPHA = (17, 20)
    COMMANDS = (20, 24)
    JERK = (24, 27)
    SNAP = (27, 30)

    @property
    def start(self):
        return self.value[0]

    @property
    def end(self):
        return self.value[1]

    @property
    def slice(self):
        return slice(self.start, self.end)

# Module-level so other places can reuse this header map.
TRAJ_HEADER_MAP = {
    TrajColumns.TIME:     ["t"],
    TrajColumns.POS:      ["px", "py", "pz"],
    TrajColumns.QUAT:     ["qw", "qx", "qy", "qz"],
    TrajColumns.VEL:      ["vx", "vy", "vz"],
    TrajColumns.OMEGA:    ["wx", "wy", "wz"],
    TrajColumns.ACC:      ["ax", "ay", "az"],
    TrajColumns.ALPHA:    ["alphax", "alphay", "alphaz"],
    TrajColumns.COMMANDS: ["u0", "u1", "u2", "u3"],
    TrajColumns.JERK:     ["jx", "jy", "jz"],
    TrajColumns.SNAP:     ["sx", "sy", "sz"],
}
