"""Trajectory tracking at the PX4 acceleration-setpoint level: point mass, action [a_cmd (3), heading (2)]."""
import functools
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import FrozenDict

from lafr.envs.state_traj_tracking_env import EnvState, RefInfo, RefTrajTimeScale, StateTrajTrackingEnv
from lafr.modules.acc_residual_module import acc_residual
from lafr.objects import TrajColumns
from lafr.objects.point_mass import PointMassState, point_mass_rk4
from lafr.online_learning.sitl_flight import heading_command, yaw_target_dir
from lafr.utils.math import smooth_l1


class AccTrackingEnv(StateTrajTrackingEnv):
    """StateTrajTrackingEnv on the point mass of lafr.objects.point_mass.

    yaw_target: fixed (nose along ENU +x), centre (toward ref_center) or corner (toward yaw_corner, the room
    corner off the figure-8's axis). Obs: the rotation columns become [cos, sin] of the heading and of the yaw
    target. Reward: w_rot weighs the yaw cost 1 - cos(psi - psi_target), faded to 0 within 0.5 m of the point;
    w_acc compares the lagged acceleration with the reference; w_omega is unused.

    yaw_delay [s]: dead time before a yaw setpoint starts to act (rounded to whole steps). The setpoint is
    still psi + turn at command time, but the heading follows the one sent yaw_delay earlier, held in
    PointMassState.psi_cmd_queue. The real Charpi (2026-12-08) fits k_psi 5.25 /s after 100 ms; without
    it, online updates raised the yaw gain until the nose oscillated at 2.5 Hz. Obs are unchanged.
    """

    ROT_OBS_DIM = 4

    def __init__(self, *, yaw_target: str = "fixed", yaw_corner=(2.0, 2.0), acc_lag_rate=6.0,
                 yaw_lag_rate: float = 2.5, yaw_delay: float = 0.0, acc_max=(15.0, 15.0, 6.0),
                 forward_residual: bool = False, backprop_residual: bool = False, **kwargs):
        if yaw_target not in ("fixed", "centre", "corner"):
            raise ValueError(f"yaw_target must be fixed, centre or corner, got {yaw_target!r}")
        # The heading outputs turn relative to the heading at command time, so no action delay (a yaw dead time
        # is yaw_delay, which keeps the obs and the action history as they are).
        if kwargs.get("delay", 0.02) != 0.0:
            raise ValueError("AccTrackingEnv needs delay: 0.0")
        if yaw_delay < 0.0:
            raise ValueError(f"yaw_delay must be >= 0, got {yaw_delay}")
        self.n_yaw_delay = int(round(float(yaw_delay) / float(kwargs.get("dt", 0.02))))
        centre = kwargs.get("ref_center") or (0.0, 0.0, 0.0)
        point = {"fixed": None, "centre": centre[:2], "corner": yaw_corner}[yaw_target]
        self.yaw_point = None if point is None else np.asarray(point, dtype=np.float32)
        self.k_a = jnp.broadcast_to(jnp.asarray(acc_lag_rate, jnp.float32), (3,))
        self.k_psi = float(yaw_lag_rate)
        self.acc_max = jnp.asarray(acc_max, jnp.float32)
        self.forward_residual = bool(forward_residual)
        self.backprop_residual = bool(backprop_residual)
        super().__init__(**kwargs)

    @property
    def residual_kwargs(self) -> dict:
        return {"lag_rates": (np.asarray(self.k_a), self.k_psi)}

    def _action_setup(self):
        # heading_command bounds the turn, so the heading outputs' box never binds: a binding clip passes no
        # gradient and trapped training at the bound, spinning.
        high = jnp.concatenate([self.acc_max, jnp.full(2, 100.0)])
        return jnp.zeros(5), -high, high

    def _yaw_target(self, p):
        # The target is given, not optimized: no gradient into p (it grows like 1 / d at the centre, which the
        # path crosses, and moving toward the centre would switch the gated cost off).
        return jax.lax.stop_gradient(yaw_target_dir(p, self.yaw_point, jnp))

    def _rot_obs(self, qs) -> jax.Array:
        t, _ = self._yaw_target(qs.p)
        return jnp.concatenate([jnp.stack([jnp.cos(qs.psi), jnp.sin(qs.psi)]), t])

    def yaw_cost(self, qs) -> jax.Array:
        """1 - cos(psi - psi_target), times the centre gate."""
        t, gate = self._yaw_target(qs.p)
        return gate * (1.0 - jnp.cos(qs.psi) * t[0] - jnp.sin(qs.psi) * t[1])

    def rot_err(self, qs, ref_info: RefInfo) -> jax.Array:
        return 2.0 * self.yaw_cost(qs)  # ~ squared heading error [rad^2], as the SO(3) term

    def _get_reward(self, last_state: EnvState, next_state: EnvState, ref_info: RefInfo) -> jax.Array:
        qs, w = next_state.quadrotor_state, self.reward_weights
        action_curr, action_last = next_state.last_actions[-1], last_state.last_actions[-1]
        tracking_cost = (
            w.w_pos * smooth_l1(qs.p - ref_info.pos)
            + w.w_vel * smooth_l1(qs.v - ref_info.vel)
            + w.w_acc * smooth_l1(qs.a - ref_info.acc)
            + w.w_rot * self.yaw_cost(qs)
        )
        action_cost = (w.w_action_hover * smooth_l1(action_curr - self.hovering_action)
                       + w.w_action_smooth * smooth_l1(action_curr - action_last))
        reward = -self.dt * (tracking_cost + action_cost)
        return jnp.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0) if self.nan_guard else reward

    def yaw_setpoint_queue_step(self, queue: jax.Array, psi_cmd: jax.Array) -> tuple[jax.Array, jax.Array]:
        """(acting yaw setpoint, next queue): the oldest queued setpoint acts and psi_cmd joins the back.

        With no yaw delay the queue is empty and psi_cmd acts at once (the original model).
        """
        if self.n_yaw_delay == 0:
            return psi_cmd, queue
        return queue[0], jnp.concatenate([queue[1:], jnp.reshape(psi_cmd, (1,))])

    def step_dynamics_only(self, state: EnvState, action: jax.Array, res_model_params: FrozenDict) -> EnvState:
        action = jnp.clip(action, self._action_low, self._action_high)
        last_actions = jnp.roll(state.last_actions, shift=-1, axis=0).at[-1].set(action)
        qs, u = state.quadrotor_state, last_actions[0]
        a_cmd = u[:3]
        psi_cmd, queue = self.yaw_setpoint_queue_step(qs.psi_cmd_queue, heading_command(qs.psi, u[3:], jnp))
        step = functools.partial(point_mass_rk4, qs, a_cmd, psi_cmd, self.k_a, self.k_psi, self.dt)
        nxt = step()
        if self.forward_residual:
            res = jax.lax.stop_gradient(res_model_params)
            with_res = step(lambda p, v, a, psi: acc_residual(res, p, v, a, psi, a_cmd, psi_cmd))
            # Forward through the residual; backward through the nominal model unless backprop_residual.
            nxt = with_res if self.backprop_residual else jax.tree.map(
                lambda n, r: n + jax.lax.stop_gradient(r - n), nxt, with_res)
        nxt = nxt.replace(v=nxt.v + state.dr_force / self.quadrotor._mass * self.dt, psi_cmd_queue=queue)
        return state.replace(time=state.time + self.dt, step_idx=state.step_idx + 1, quadrotor_state=nxt,
                             last_actions=last_actions)

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, key, state: Optional[EnvState] = None,
              ref_traj_time_scale: RefTrajTimeScale = None) -> tuple[EnvState, jax.Array]:
        if state is not None:
            obs, _ = self._get_obs(state, state.time + state.init_ref_traj_idx * self.dt, ref_traj_time_scale)
            return state, obs

        ref_traj, time_scale = self._parse_ref(ref_traj_time_scale)
        num_points = jnp.floor(ref_traj.shape[0] * time_scale).astype(jnp.int32)
        key_start, key_p, key_psi, key_v, key_vs, key_force = jax.random.split(key, 6)
        max_start = jnp.maximum(self.min_init_ref_traj_idx + 1,
                                jnp.minimum(self.max_init_ref_traj_idx + 1, num_points))
        start_idx = jax.random.randint(key_start, (), self.min_init_ref_traj_idx, max_start)
        row = ref_traj[start_idx]

        p = row[TrajColumns.POS.slice] + jax.random.normal(key_p, (3,)) * self.position_std
        v = row[TrajColumns.VEL.slice] + jax.random.normal(key_v, (3,)) * self.velocity_std
        if self.velocity_scale_std > 0.0:
            v = v * jax.random.uniform(key_vs) * self.velocity_scale_std
        v = jnp.clip(v, self.v_min / (time_scale * time_scale), self.v_max / (time_scale * time_scale))
        t, _ = self._yaw_target(p)
        psi = jnp.arctan2(t[1], t[0]) + self.yaw_scale * jax.random.uniform(key_psi, minval=-jnp.pi, maxval=jnp.pi)
        psi = jnp.arctan2(jnp.sin(psi), jnp.cos(psi))
        qs = PointMassState(p=p, v=v, a=row[TrajColumns.ACC.slice], psi=psi,
                            psi_cmd_queue=jnp.full((self.n_yaw_delay,), psi))  # in-flight setpoints hold heading
        dr_force = jax.random.uniform(key_force, (3,), minval=-self.dr_force_max, maxval=self.dr_force_max)
        state = EnvState(time=0.0, step_idx=0, quadrotor_state=qs,
                         last_actions=jnp.tile(self.hovering_action, (self.num_last_actions, 1)),
                         init_ref_traj_idx=start_idx, dr_force=dr_force)
        obs, _ = self._get_obs(state, state.init_ref_traj_idx * self.dt, ref_traj_time_scale)
        return state, obs


def env_class(env_cfg: dict, dyn_cfg: dict):
    """(env class, extra kwargs) for a cfg's env: block; level: acc selects AccTrackingEnv."""
    if env_cfg.get("level", "ctbr") != "acc":
        return StateTrajTrackingEnv, {}
    return AccTrackingEnv, {
        "yaw_target": env_cfg.get("yaw_target", "fixed"), "yaw_corner": env_cfg.get("yaw_corner", (2.0, 2.0)),
        "acc_lag_rate": env_cfg["acc_lag_rate"],
        "yaw_lag_rate": env_cfg["yaw_lag_rate"], "yaw_delay": float(env_cfg.get("yaw_delay", 0.0)),
        "acc_max": env_cfg.get("acc_max", (15.0, 15.0, 6.0)),
        "forward_residual": dyn_cfg["forward_residual"], "backprop_residual": dyn_cfg["backprop_residual"],
    }
