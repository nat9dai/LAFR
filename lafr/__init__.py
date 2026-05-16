import os

LAFR_PATH = os.path.dirname(os.path.realpath(__file__))

# Top-level re-exports of the most commonly used public API. Defined after
# LAFR_PATH so submodules that do `from lafr import LAFR_PATH` at import
# time keep working.
from lafr.algos.bptt import train_bptt
from lafr.envs.state_traj_tracking_env import StateTrajTrackingEnv
from lafr.objects import (
    Quadrotor,
    QuadrotorState,
    ReferencePolyTraj,
    ReferenceTraj,
)

__all__ = [
    "LAFR_PATH",
    "Quadrotor",
    "QuadrotorState",
    "ReferencePolyTraj",
    "ReferenceTraj",
    "StateTrajTrackingEnv",
    "train_bptt",
]
