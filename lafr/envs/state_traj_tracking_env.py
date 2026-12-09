"""Quadrotor trajectory-tracking environment (paper-faithful, tracking-only)."""

import functools
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import chex
import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np
from flax.core import FrozenDict
from jax.scipy.spatial.transform import Rotation

import lafr.envs.env_base as env_base
from lafr.envs.env_base import EnvTransition
from lafr.objects import (
    Quadrotor,
    QuadrotorState,
    WorldBox,
    TrajColumns,
    ReferencePolyTraj,
)
from lafr.utils import spaces
from lafr.utils.math import smooth_l1
from lafr.utils.pytrees import field_jnp
from lafr.utils.random import random_rotation
from lafr import LAFR_PATH


RefTrajTimeScale = Optional[Tuple[jax.Array, jax.Array]]


@dataclass(frozen=True)
class ObsConfig:
    """Observation layout.

    Default produces the 26-dim paper observation:
        pos(3) | rot_cols(6) | vel(3) | last_actions(4*N) | ref_pos(3) | ref_vel(3)
    """

    include_pos: bool = True
    include_rot_cols: bool = True       # first 2 columns of R, flattened (6 dims)
    include_vel: bool = True
    include_last_actions: bool = True
    include_ref_pos: bool = True
    include_ref_vel: bool = True


@dataclass(frozen=True)
class RewardWeights:
    """Tracking reward weights (paper-faithful)."""

    w_pos: float = 5.0
    w_vel: float = 0.1
    w_omega: float = 0.01
    w_acc: float = 0.01
    w_rot: float = 1.0
    w_action_hover: float = 0.05
    w_action_smooth: float = 0.4


@jdc.pytree_dataclass
class RefInfo:
    """Reference targets at an absolute time."""

    ref_traj: jax.Array
    time_scale: jax.Array
    target_idx: jax.Array
    pos: jax.Array
    vel: jax.Array
    omega: jax.Array
    acc: jax.Array
    quat_wxyz: jax.Array  # [w, x, y, z]


@jdc.pytree_dataclass
class EnvState(env_base.EnvState):
    time: float
    step_idx: int
    quadrotor_state: QuadrotorState
    last_actions: jax.Array
    init_ref_traj_idx: int = 0
    # Per-env constant external-force perturbation [N], resampled per rollout.
    dr_force: jax.Array = field_jnp([0.0, 0.0, 0.0])


class StateTrajTrackingEnv(env_base.Env[EnvState]):
    """Quadrotor trajectory-tracking env with synchronized absolute-time obs/reward."""

    ROT_OBS_DIM = 6  # obs slot of include_rot_cols
    residual_kwargs: dict = {}  # extra train_residual_model kwargs (the acc level adds its lag rates)

    def __init__(
        self,
        *,
        max_steps_in_episode: int = 10000,
        dt: float = 0.02,
        delay: float = 0.02,
        yaw_scale: float = 0.1,
        pitch_roll_scale: float = 0.1,
        position_std: float = 0.1,
        velocity_std: float = 0.1,
        omega_std: float = 0.1,
        velocity_scale_std: float = 1.0,
        dr_force_max: float = 0.0,
        quad_obj: Optional[Quadrotor] = None,
        from_start: bool = True,
        init_time_scale: float = 1.0,
        min_time_scale: float = 1.0,
        obs_config: ObsConfig = ObsConfig(),
        reward_weights: RewardWeights = RewardWeights(),
        nan_guard: bool = False,
        ref_size: Optional[Tuple[float, float]] = None,
        ref_yaw_deg: float = 0.0,
        ref_center: Optional[Tuple[float, float, float]] = None,
        ref_file: Optional[str] = None,
    ):
        # Sim params
        self.max_steps_in_episode = int(max_steps_in_episode)
        self.dt = float(dt)
        assert delay >= 0.0, "Delay must be non-negative"
        self.delay = float(delay)
        self.num_last_actions = int(np.ceil(self.delay / self.dt)) + 1

        # Reset noise
        self.yaw_scale = float(yaw_scale)
        self.pitch_roll_scale = float(pitch_roll_scale)
        self.position_std = float(position_std)
        self.velocity_std = float(velocity_std)
        self.velocity_scale_std = float(velocity_scale_std)
        self.omega_std = float(omega_std)
        self.dr_force_max = float(dr_force_max)

        # Quadrotor
        self.quadrotor = quad_obj if quad_obj is not None else Quadrotor.default_quadrotor()
        self.omega_min = self.quadrotor._omega_max * -1
        self.omega_max = self.quadrotor._omega_max
        self.thrust_min = self.quadrotor._thrust_min
        self.thrust_max = self.quadrotor._thrust_max

        self.hovering_action, self._action_low, self._action_high = self._action_setup()

        # Delayed integration split (one or two sub-steps depending on delay vs dt)
        self._dt_1 = float(self.delay - (self.num_last_actions - 2) * self.dt)
        self._use_two_step = bool(self._dt_1 < self.dt)
        self._dt_2 = float(self.dt - self._dt_1)

        self.obs_config = obs_config
        self.reward_weights = reward_weights
        self.nan_guard = bool(nan_guard)

        # Reference trajectory (polynomial, resampled to dt)
        self.init_time_scale = float(init_time_scale)
        self.min_time_scale = float(min_time_scale)
        # ref_file: a name in objects/reference_traj_files (tools/make_ref.py writes them) or an absolute path
        ref_path = os.path.join(LAFR_PATH, "objects", "reference_traj_files", ref_file or "main_traj.txt")
        self.ref_poly = ReferencePolyTraj.from_txt(ref_path, self.dt, init_time_scale)
        if ref_size is not None:
            self.ref_poly = self.ref_poly.transformed(ref_size, ref_yaw_deg, ref_center, self.dt)
        self.T_raw = self.ref_poly.duration_raw
        self.ref_poly, num_ref_points = self.ref_poly.precompute(self.dt)
        self.ref_traj = self.ref_poly.ref_traj
        self.min_init_ref_traj_idx = 0
        self.max_init_ref_traj_idx = max(0, int(num_ref_points) - self.max_steps_in_episode)
        if from_start:
            self.max_init_ref_traj_idx = 1

        # Bounds for normalization (computed from the resampled reference)
        pos_margin = jnp.array([3.5, 3.5, 3.5])
        vel_margin = jnp.array([3.5, 3.5, 3.5])
        pos_bounds = jnp.stack(
            [jnp.min(self.ref_traj[:, TrajColumns.POS.slice], axis=0),
             jnp.max(self.ref_traj[:, TrajColumns.POS.slice], axis=0)], axis=1)
        vel_bounds = jnp.stack(
            [jnp.min(self.ref_traj[:, TrajColumns.VEL.slice], axis=0),
             jnp.max(self.ref_traj[:, TrajColumns.VEL.slice], axis=0)], axis=1)
        self.init_vel_bounds = vel_bounds
        vel_bounds = vel_bounds / self.min_time_scale
        self.world_box = WorldBox(pos_bounds[:, 0] - pos_margin, pos_bounds[:, 1] + pos_margin)
        self.v_min = vel_bounds[:, 0] - vel_margin
        self.v_max = vel_bounds[:, 1] + vel_margin

        # Obs bounds (used by MinMaxObservationWrapper)
        self._obs_low, self._obs_high = self._build_obs_bounds()

        # Verify obs dim
        _, dummy_obs = self.reset(jax.random.PRNGKey(0))
        assert self.observation_space.shape[0] == dummy_obs.shape[0] == self._obs_low.shape[0], (
            f"Obs dim mismatch: space={self.observation_space.shape[0]}, actual={dummy_obs.shape[0]}"
        )

    def _action_setup(self) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """(hover action, low, high) of [collective thrust N, body rates rad/s]."""
        hover = jnp.array([9.81 * self.quadrotor._mass, 0.0, 0.0, 0.0])
        low = jnp.concatenate([jnp.array([self.thrust_min * 4.0]), self.omega_min])
        high = jnp.concatenate([jnp.array([self.thrust_max * 4.0]), self.omega_max])
        return hover, low, high

    # ------------------------------------------------------------------
    # Reference helpers
    # ------------------------------------------------------------------
    def _parse_ref(self, ref_traj_time_scale: RefTrajTimeScale) -> Tuple[jax.Array, jax.Array]:
        if ref_traj_time_scale is None:
            return self.ref_traj, jnp.asarray(self.init_time_scale)
        return ref_traj_time_scale

    def _get_ref_info(self, time_abs: jax.Array, ref_traj_time_scale: RefTrajTimeScale) -> RefInfo:
        ref_traj, time_scale = self._parse_ref(ref_traj_time_scale)
        total_cycle_duration = self.T_raw * time_scale
        t_cycle = time_abs % (total_cycle_duration + 1e-6)
        target_idx = (t_cycle / self.dt).astype(jnp.int32)

        n_eff = jnp.array(total_cycle_duration / self.dt, dtype=jnp.int32)
        max_idx = jnp.maximum(jnp.minimum(n_eff - 1, ref_traj.shape[0] - 1), 0)
        target_idx = jnp.clip(target_idx, 0, max_idx)

        return RefInfo(
            ref_traj=ref_traj,
            time_scale=time_scale,
            target_idx=target_idx,
            pos=ref_traj[target_idx, TrajColumns.POS.slice],
            vel=ref_traj[target_idx, TrajColumns.VEL.slice],
            omega=ref_traj[target_idx, TrajColumns.OMEGA.slice],
            acc=ref_traj[target_idx, TrajColumns.ACC.slice],
            quat_wxyz=ref_traj[target_idx, TrajColumns.QUAT.slice],
        )

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _build_obs_bounds(self) -> Tuple[jax.Array, jax.Array]:
        cfg = self.obs_config
        lows, highs = [], []
        if cfg.include_pos:
            lows.append(self.world_box.min); highs.append(self.world_box.max)
        if cfg.include_rot_cols:
            lows.append(-jnp.ones(self.ROT_OBS_DIM)); highs.append(jnp.ones(self.ROT_OBS_DIM))
        if cfg.include_vel:
            lows.append(self.v_min); highs.append(self.v_max)
        if cfg.include_last_actions:
            n = self.num_last_actions
            lows.append(jnp.tile(self._action_low, (n,)))
            highs.append(jnp.tile(self._action_high, (n,)))
        if cfg.include_ref_pos:
            lows.append(self.world_box.min); highs.append(self.world_box.max)
        if cfg.include_ref_vel:
            lows.append(self.v_min); highs.append(self.v_max)
        low = jnp.concatenate(lows) if lows else jnp.zeros((0,))
        high = jnp.concatenate(highs) if highs else jnp.zeros((0,))
        return low, high

    def _get_obs(self, state: EnvState, time_abs: jax.Array,
                 ref_traj_time_scale: RefTrajTimeScale) -> Tuple[jax.Array, RefInfo]:
        ref_info = self._get_ref_info(time_abs, ref_traj_time_scale)
        cfg = self.obs_config
        parts = []
        if cfg.include_pos:
            parts.append(state.quadrotor_state.p)
        if cfg.include_rot_cols:
            parts.append(self._rot_obs(state.quadrotor_state))
        if cfg.include_vel:
            parts.append(state.quadrotor_state.v)
        if cfg.include_last_actions:
            parts.append(state.last_actions.reshape(-1))
        if cfg.include_ref_pos:
            parts.append(ref_info.pos)
        if cfg.include_ref_vel:
            parts.append(ref_info.vel)
        obs = jnp.concatenate(parts, axis=-1) if parts else jnp.zeros((0,))
        if self.nan_guard:
            obs = jnp.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return obs, ref_info

    def _rot_obs(self, qs) -> jax.Array:
        return qs.R[:, 0:2].T.reshape(-1)

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------
    def _get_reward(self, last_state: EnvState, next_state: EnvState, ref_info: RefInfo) -> jax.Array:
        quad = next_state.quadrotor_state
        w = self.reward_weights
        action_curr = next_state.last_actions[-1]
        action_last = last_state.last_actions[-1]

        # Rotation cost: 1 - |<q_curr, q_ref>|
        q_target_xyzw = jnp.roll(ref_info.quat_wxyz, shift=-1)
        q_curr_xyzw = Rotation.from_matrix(quad.R).as_quat()
        rot_cost = w.w_rot * (1.0 - jnp.abs(jnp.dot(q_curr_xyzw, q_target_xyzw)))

        tracking_cost = (
            w.w_pos * smooth_l1(quad.p - ref_info.pos)
            + w.w_vel * smooth_l1(quad.v - ref_info.vel)
            + w.w_omega * smooth_l1(quad.omega - ref_info.omega)
            + w.w_acc * smooth_l1(quad.acc - ref_info.acc)
            + rot_cost
        )
        action_cost = (
            w.w_action_hover * smooth_l1(action_curr - self.hovering_action)
            + w.w_action_smooth * smooth_l1(action_curr - action_last)
        )
        reward = -self.dt * (tracking_cost + action_cost)
        if self.nan_guard:
            reward = jnp.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)
        return reward

    def rot_err(self, qs, ref_info: RefInfo) -> jax.Array:
        """Squared SO(3) geodesic distance to the reference attitude (ATS error metric, paper Eq. 8)."""
        q_ref_xyzw = jnp.concatenate([ref_info.quat_wxyz[1:], ref_info.quat_wxyz[:1]])
        R_ref = Rotation.from_quat(q_ref_xyzw).as_matrix()
        rotvec = Rotation.from_matrix(qs.R.T @ R_ref).as_rotvec()
        return jnp.sum(rotvec ** 2, axis=-1)

    # ------------------------------------------------------------------
    # Pure dynamics step (used by ATS one-step counterfactual)
    # ------------------------------------------------------------------
    def step_dynamics_only(self, state: EnvState, action: jax.Array,
                           res_model_params: FrozenDict) -> EnvState:
        action = jnp.clip(action, self._action_low, self._action_high)
        last_actions = jnp.roll(state.last_actions, shift=-1, axis=0).at[-1].set(action)

        action_1 = last_actions[0]
        quad_state = self.quadrotor.step(
            state.quadrotor_state, action_1[0], action_1[1:], self._dt_1, res_model_params,
        )
        if self._use_two_step:
            action_2 = last_actions[1]
            quad_state = self.quadrotor.step(
                quad_state, action_2[0], action_2[1:], self._dt_2, res_model_params,
            )

        quad_state = quad_state.replace(
            v=quad_state.v + state.dr_force / self.quadrotor._mass * self.dt,
        )

        return state.replace(
            time=state.time + self.dt,
            step_idx=state.step_idx + 1,
            quadrotor_state=quad_state,
            last_actions=last_actions,
        )

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------
    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, key, state: Optional[EnvState] = None,
              ref_traj_time_scale: RefTrajTimeScale = None) -> tuple[EnvState, jax.Array]:
        # Obs-only refresh keeping the existing physical state
        if state is not None:
            t_abs = state.time + state.init_ref_traj_idx * self.dt
            obs, _ = self._get_obs(state, t_abs, ref_traj_time_scale)
            return state, obs

        ref_traj, time_scale = self._parse_ref(ref_traj_time_scale)
        N = ref_traj.shape[0]
        num_points = jnp.floor(N * time_scale).astype(jnp.int32)

        key_start, key_p, key_R, key_v, key_omega, key_dr, key_force = jax.random.split(key, 7)

        max_start = jnp.minimum(self.max_init_ref_traj_idx + 1, num_points)
        max_start = jnp.maximum(self.min_init_ref_traj_idx + 1, max_start)
        start_idx = jax.random.randint(
            key_start, shape=(), minval=self.min_init_ref_traj_idx, maxval=max_start,
        )

        p_target = ref_traj[start_idx, TrajColumns.POS.slice]
        quat_target = ref_traj[start_idx, TrajColumns.QUAT.slice]  # [w, x, y, z]
        v_target = ref_traj[start_idx, TrajColumns.VEL.slice]
        omega_target = ref_traj[start_idx, TrajColumns.OMEGA.slice]

        p = p_target + jax.random.normal(key_p, (3,)) * self.position_std
        rot_target = Rotation.from_quat(jnp.array(
            [quat_target[1], quat_target[2], quat_target[3], quat_target[0]]
        ))
        rot_noise = random_rotation(key_R, self.yaw_scale, self.pitch_roll_scale, self.pitch_roll_scale)
        R = (rot_target * rot_noise).as_matrix()

        v = v_target + jax.random.normal(key_v, (3,)) * self.velocity_std
        if self.velocity_scale_std > 0.0:
            key_v, key_vs = jax.random.split(key_v)
            v = v * jax.random.uniform(key_vs) * self.velocity_scale_std
        v = jnp.clip(v, self.v_min / (time_scale * time_scale), self.v_max / (time_scale * time_scale))

        omega = omega_target + jax.random.normal(key_omega, (3,)) * self.omega_std
        omega = jnp.clip(omega, self.omega_min, self.omega_max)

        quad = self.quadrotor.create_state(p=p, R=R, v=v, omega=omega, dr_key=key_dr)
        last_actions = jnp.tile(self.hovering_action, (self.num_last_actions, 1))

        dr_force = jax.random.uniform(
            key_force, (3,),
            minval=-self.dr_force_max,
            maxval=self.dr_force_max,
        )

        state = EnvState(
            time=0.0,
            step_idx=0,
            quadrotor_state=quad,
            last_actions=last_actions,
            init_ref_traj_idx=start_idx,
            dr_force=dr_force,
        )
        t_abs = state.init_ref_traj_idx * self.dt
        obs, _ = self._get_obs(state, t_abs, ref_traj_time_scale)
        return state, obs

    @functools.partial(jax.jit, static_argnums=(0,))
    def _step(self, state: EnvState, action: jax.Array, res_model_params: FrozenDict,
              key: chex.PRNGKey, ref_traj_time_scale: RefTrajTimeScale = None) -> EnvTransition:
        next_state = self.step_dynamics_only(state, action, res_model_params)
        next_time_abs = next_state.init_ref_traj_idx * self.dt + next_state.time
        obs, ref_info = self._get_obs(next_state, next_time_abs, ref_traj_time_scale)
        reward = self._get_reward(state, next_state, ref_info)
        terminated = self._is_colliding(next_state)
        truncated = jnp.greater_equal(next_state.step_idx, self.max_steps_in_episode)
        return EnvTransition(next_state, obs, reward, terminated, truncated, dict())

    # ------------------------------------------------------------------
    # Spaces & termination
    # ------------------------------------------------------------------
    @property
    def action_space(self) -> spaces.Box:
        return spaces.Box(self._action_low, self._action_high, shape=self._action_low.shape)

    @property
    def observation_space(self) -> spaces.Box:
        return spaces.Box(self._obs_low, self._obs_high, shape=(self._obs_low.shape[0],))

    def _is_colliding(self, state: EnvState) -> jax.Array:
        return jnp.logical_not(self.world_box.contains(state.quadrotor_state.p))
