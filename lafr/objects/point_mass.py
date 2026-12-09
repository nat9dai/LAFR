"""Point mass at the PX4 acceleration-setpoint level (DiffPhysDrone style).

State p, v (world ENU, m, m/s), a (lagged acceleration, m/s^2) and heading psi (ENU yaw, rad).
a follows a_cmd and psi follows psi_cmd, each with a first-order lag; the heading does not change a.
psi_cmd_queue holds the yaw setpoints still in flight (AccTrackingEnv yaw_delay); empty = no delay.
"""
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc

from lafr.online_learning.sitl_flight import wrap
from lafr.utils.pytrees import CustomPyTree, field_jnp


@jdc.pytree_dataclass
class PointMassState(CustomPyTree):
    p: jax.Array = field_jnp([0.0, 0.0, 0.0])
    v: jax.Array = field_jnp([0.0, 0.0, 0.0])
    a: jax.Array = field_jnp([0.0, 0.0, 0.0])
    psi: jax.Array = field_jnp(0.0)
    # (n,) ENU yaw setpoints [rad] sent but not yet acting, oldest first; n = yaw dead time / dt.
    psi_cmd_queue: jax.Array = field_jnp([])


def point_mass_rk4(s: PointMassState, a_cmd, psi_cmd, k_a, k_psi, dt,
                   res_fn: Optional[Callable] = None) -> PointMassState:
    """One RK4 step of p' = v, v' = a + a_res, a' = k_a (a_cmd - a), psi' = k_psi wrap(psi_cmd - psi) + r_res.

    k_a: (3,) or scalar [1/s]; k_psi [1/s]. res_fn(p, v, a, psi) -> (a_res (3,), r_res ()) is evaluated
    at every stage, like the residual in Quadrotor.lowfid_dynamics_with_res.
    """
    def f(p, v, a, psi):
        a_res, r_res = (0.0, 0.0) if res_fn is None else res_fn(p, v, a, psi)
        return v, a + a_res, k_a * (a_cmd - a), k_psi * wrap(psi_cmd - psi, jnp) + r_res

    x = (s.p, s.v, s.a, s.psi)
    k1 = f(*x)
    k2 = f(*(xi + 0.5 * dt * ki for xi, ki in zip(x, k1)))
    k3 = f(*(xi + 0.5 * dt * ki for xi, ki in zip(x, k2)))
    k4 = f(*(xi + dt * ki for xi, ki in zip(x, k3)))
    p, v, a, psi = (xi + dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4) for xi, a1, a2, a3, a4 in zip(x, k1, k2, k3, k4))
    return s.replace(p=p, v=v, a=a, psi=wrap(psi, jnp))
