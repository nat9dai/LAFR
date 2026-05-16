# reference_traj_base.py

import jax.numpy as jnp


# ============================================================
#  Flatness map (JAX pure function)
# ============================================================
def flatness_map_jax(
    vel, acc, jerk, psi, dpsi,
    mass, grav, dh, dv, cp, veps
):
    """
    vel, acc, jerk: [..., 3]
    psi, dpsi:     [..., ]

    Returns:
        thr   : [...]
        quat  : [..., 4]   (wxyz)
        omega : [..., 3]
    """

    # ---------------------------------------
    # unpack
    # ---------------------------------------
    v0, v1, v2 = vel[..., 0], vel[..., 1], vel[..., 2]
    a0, a1, a2 = acc[..., 0], acc[..., 1], acc[..., 2]
    j0, j1, j2 = jerk[..., 0], jerk[..., 1], jerk[..., 2]

    # ---------------------------------------
    # w = (1 + cp*||v||) * v
    # ---------------------------------------
    v_norm = jnp.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + veps)
    w_term = 1.0 + cp * v_norm

    w0 = w_term * v0
    w1 = w_term * v1
    w2 = w_term * v2

    dh_over_m = dh / mass

    # ---------------------------------------
    # z_u (unnormalized thrust direction)
    # ---------------------------------------
    zu0 = a0 + dh_over_m * w0
    zu1 = a1 + dh_over_m * w1
    zu2 = a2 + dh_over_m * w2 + grav

    zu_norm_sqr = zu0 * zu0 + zu1 * zu1 + zu2 * zu2
    zu_norm = jnp.sqrt(zu_norm_sqr + veps)

    z0 = zu0 / zu_norm
    z1 = zu1 / zu_norm
    z2 = zu2 / zu_norm

    # ---------------------------------------
    # Ng projection matrix
    # ---------------------------------------
    den_ng = zu_norm_sqr * zu_norm + veps

    ng00 = (zu1 * zu1 + zu2 * zu2) / den_ng
    ng01 = -(zu0 * zu1) / den_ng
    ng02 = -(zu0 * zu2) / den_ng
    ng11 = (zu0 * zu0 + zu2 * zu2) / den_ng
    ng12 = -(zu1 * zu2) / den_ng
    ng22 = (zu0 * zu0 + zu1 * zu1) / den_ng

    # ---------------------------------------
    # dw/dt
    # ---------------------------------------
    v_dot_a = v0 * a0 + v1 * a1 + v2 * a2
    dw_term = cp * v_dot_a / v_norm

    dw0 = w_term * a0 + dw_term * v0
    dw1 = w_term * a1 + dw_term * v1
    dw2 = w_term * a2 + dw_term * v2

    dz0_term = j0 + dh_over_m * dw0
    dz1_term = j1 + dh_over_m * dw1
    dz2_term = j2 + dh_over_m * dw2

    dz0 = ng00 * dz0_term + ng01 * dz1_term + ng02 * dz2_term
    dz1 = ng01 * dz0_term + ng11 * dz1_term + ng12 * dz2_term
    dz2 = ng02 * dz0_term + ng12 * dz1_term + ng22 * dz2_term

    # ---------------------------------------
    # thr
    # ---------------------------------------
    f0 = mass * a0 + dv * w0
    f1 = mass * a1 + dv * w1
    f2 = mass * (a2 + grav) + dv * w2
    thr = z0 * f0 + z1 * f1 + z2 * f2

    # ---------------------------------------
    # quaternion
    # ---------------------------------------
    tilt_den = jnp.sqrt(2.0 * (1.0 + z2 + veps))
    tilt0 = 0.5 * tilt_den
    tilt1 = -z1 / tilt_den
    tilt2 = z0 / tilt_den

    half_psi = psi * 0.5
    c_hp = jnp.cos(half_psi)
    s_hp = jnp.sin(half_psi)

    q0 = tilt0 * c_hp
    q1 = tilt1 * c_hp + tilt2 * s_hp
    q2 = tilt2 * c_hp - tilt1 * s_hp
    q3 = tilt0 * s_hp
    quat = jnp.stack([q0, q1, q2, q3], axis=-1)

    # ---------------------------------------
    # angular velocity
    # ---------------------------------------
    cpsi = jnp.cos(psi)
    spsi = jnp.sin(psi)

    omg_den = z2 + 1.0 + veps
    omg_term = dz2 / omg_den

    omg0 = dz0 * spsi - dz1 * cpsi - (z0 * spsi - z1 * cpsi) * omg_term
    omg1 = dz0 * cpsi + dz1 * spsi - (z0 * cpsi + z1 * spsi) * omg_term
    omg2 = (z1 * dz0 - z0 * dz1) / omg_den + dpsi
    omega = jnp.stack([omg0, omg1, omg2], axis=-1)

    return thr, quat, omega