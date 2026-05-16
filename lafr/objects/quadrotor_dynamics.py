import jax
from jax import numpy as jnp

from lafr.utils.math import rotation_matrix_from_vector


def quadrotor_dyn_rk4(
    p: jax.Array,
    R: jax.Array,
    v: jax.Array,
    a_fn,
    omega_fn,
    dt: jax.Array,
    gravity: jax.Array = jnp.array([0, 0, -9.81]),
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Lie-group RK4 of the hybrid quadrotor ODE (paper Eq. 1-2).

    The translational stages advance with R_s on SO(3), so omega-residuals
    propagate into (p, v) within a single step. Final R update is the
    Magnus 1st-order closure: a single exp-map of the RK4-weighted average
    body-rate.

    a_fn(p_s, R_s, v_s)     -> world-frame dvdt (i.e. c*R_s e3 + g + a_res)
    omega_fn(p_s, R_s, v_s) -> body-rate (i.e. omega_cmd + omega_res)
    """
    # k1 (stage 0): R_s = R, advance ω locally
    R1 = R
    w1 = omega_fn(p, R1, v)
    dp1 = v
    dv1 = a_fn(p, R1, v)

    # k2 (stage dt/2)
    p2_in = p + 0.5 * dt * dp1
    v2_in = v + 0.5 * dt * dv1
    R2 = R @ rotation_matrix_from_vector(0.5 * dt * w1)
    w2 = omega_fn(p2_in, R2, v2_in)
    dp2 = v2_in
    dv2 = a_fn(p2_in, R2, v2_in)

    # k3 (stage dt/2 with k2)
    p3_in = p + 0.5 * dt * dp2
    v3_in = v + 0.5 * dt * dv2
    R3 = R @ rotation_matrix_from_vector(0.5 * dt * w2)
    w3 = omega_fn(p3_in, R3, v3_in)
    dp3 = v3_in
    dv3 = a_fn(p3_in, R3, v3_in)

    # k4 (stage dt with k3)
    p4_in = p + dt * dp3
    v4_in = v + dt * dv3
    R4 = R @ rotation_matrix_from_vector(dt * w3)
    w4 = omega_fn(p4_in, R4, v4_in)
    dp4 = v4_in
    dv4 = a_fn(p4_in, R4, v4_in)

    p_new = p + (dt / 6.0) * (dp1 + 2.0 * dp2 + 2.0 * dp3 + dp4)
    v_new = v + (dt / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)

    omega_avg = (w1 + 2.0 * w2 + 2.0 * w3 + w4) / 6.0
    R_new = R @ rotation_matrix_from_vector(dt * omega_avg)

    return p_new, R_new, v_new
