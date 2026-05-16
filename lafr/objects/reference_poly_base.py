import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
from typing import Optional
from lafr.utils.flat_map import flatness_map_jax

@jdc.pytree_dataclass
class ReferencePolyTrajBase:
    """
    Pure JAX trajectory representation.
    Safe to put inside EnvState, safe to JIT, vmap, grad.
    """

    # Field ordering rules for jax_dataclasses + JIT:
    #   1) non-default fields first (incl. static metadata),
    #   2) defaulted fields last.

    # (1a) Non-default trainable scalar.
    time_scale: jnp.ndarray

    # (1b) Static metadata — non-default, must precede any default fields.
    poly_coef: jnp.ndarray = jdc.static_field()   # [segments, K, 3]
    durations: jnp.ndarray = jdc.static_field()   # [segments]
    num_segments: int = jdc.static_field()
    degree: int = jdc.static_field()
    duration_raw: float = jdc.static_field()
    max_points: int = jdc.static_field(default=1000)

    # (2) Default-valued fields.
    ref_traj: Optional[jnp.ndarray] = None

    # ------------------------------------------------------------
    # Functional update
    # ------------------------------------------------------------
    def with_time_scale(self, s: float):
        # Wrap as jnp.array so JIT sees a Shape=()/Dtype=float32 input rather
        # than a concrete Python float (which would force a per-value retrace).
        return jdc.replace(self, time_scale=jnp.array(s, dtype=jnp.float32))
    
    
    # ============================================================
    #   Segment selection
    # ============================================================
    def _segment_and_tau(self, tau: float):
        # tau is polynomial time (= physical t / time_scale already applied).
        cum = jnp.cumsum(self.durations)

        seg_idx = jnp.sum(tau > cum)
        seg_idx = jnp.clip(seg_idx, 0, self.num_segments - 1)

        start_times = jnp.concatenate([
            jnp.zeros(1, self.durations.dtype),
            cum[:-1]
        ])
        seg_start = start_times[seg_idx]
        tau_local = tau - seg_start
        return seg_idx, tau_local

    # ============================================================
    #   Polynomial derivatives
    # ============================================================
    def _poly_derivative_coeffs(self, coeffs_seg, order):
        if order == 0:
            return coeffs_seg
        if order > self.degree:
            return jnp.zeros((1, 3), coeffs_seg.dtype)

        coeffs = coeffs_seg
        for _ in range(order):
            deg = coeffs.shape[0] - 1
            expo = jnp.arange(deg, 0, -1, dtype=coeffs.dtype)
            coeffs = coeffs[:-1] * expo[:, None]
        return coeffs

    def _poly_eval(self, coeffs_seg, tau, order):
        coeffs_d = self._poly_derivative_coeffs(coeffs_seg, order)
        y0 = coeffs_d[0]
        for i in range(1, coeffs_d.shape[0]):
            y0 = y0 * tau + coeffs_d[i]
        return y0

    # ============================================================
    #   precompute(): returns a NEW ReferencePolyTrajBase
    # ============================================================
    def precompute(
            self,
            dt: float,
            mass=1, grav=9.81,
            dh=0.0, dv=0.0, cp=0.0, veps=1e-6
    ):
        # Static trajectory (e.g. racing centerline): skip polynomial eval
        if self.num_segments == 0 and self.ref_traj is not None:
            return self, jnp.array(self.ref_traj.shape[0], dtype=jnp.int32)

        # Physical-time horizon under the current time_scale.
        T_cur = self.duration_raw * self.time_scale

        # Physical-time samples t in [0, max_points * dt).
        ts = jnp.arange(self.max_points) * dt

        # Mask of samples that lie inside the active trajectory window.
        valid = ts <= T_cur

        # Map physical time to polynomial time tau = t / s (clamped).
        s = self.time_scale
        tau_all = ts / s
        tau_all = jnp.minimum(tau_all, self.duration_raw)

        def eval_one(t, tau_raw):
            seg_idx, tau_local = self._segment_and_tau(tau_raw)
            coeffs_seg = jnp.take(self.poly_coef, seg_idx, axis=0)

            pos_tau = self._poly_eval(coeffs_seg, tau_local, 0)
            vel_tau = self._poly_eval(coeffs_seg, tau_local, 1)
            acc_tau = self._poly_eval(coeffs_seg, tau_local, 2)
            jerk_tau = self._poly_eval(coeffs_seg, tau_local, 3)
            snap_tau = self._poly_eval(coeffs_seg, tau_local, 4)

            # Chain rule: derivatives w.r.t. physical time get one extra 1/s.
            vel = vel_tau / s
            acc = acc_tau / s ** 2
            jerk = jerk_tau / s ** 3
            snap = snap_tau / s ** 4

            psi = 0.0
            dpsi = 0.0
            thr, quat, omega = flatness_map_jax(
                vel, acc, jerk,
                psi, dpsi, mass, grav, dh, dv, cp, veps
            )

            alpha = jerk
            cmds = jnp.array([0, 0, 0, 0])


            return jnp.concatenate([
                jnp.array([t]),
                pos_tau,
                quat,
                vel,
                omega,
                acc,
                alpha,
                cmds,
                jerk,
                snap,
            ], 0)

        # vmap over both physical time t and polynomial time tau.
        ref_full = jax.vmap(eval_one)(ts, tau_all)

        N_eff = jnp.sum(valid).astype(jnp.int32)
        N_eff = jnp.clip(N_eff, 1, self.max_points)

        return jdc.replace(self, ref_traj=ref_full), N_eff
