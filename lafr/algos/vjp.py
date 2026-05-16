# lafr/lafr/algos/vjp.py
"""Paper-faithful closed-loop sensitivity ATS (paper Eq. 8-11).

Implements the tangent-linear sensitivity recursion
    S_{k+1} = A_k S_k + B_k du/dalpha,
with A_k = ∂F/∂x and B_k = ∂F/∂u *evaluated at the real rollout* (x̄_k, ū_k).
The linearization point re-anchors at every collected real state via JVP, so
the propagated sensitivity stays grounded in physical observations even at the
horizon end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp

from lafr.utils.math import normalize


@dataclass(frozen=True)
class ATSTimeScaleConfig:
    """Adaptive Temporal Scaling potential parameters."""

    min_time_scale: float = 0.6
    max_time_scale: float = 1.0
    lr: float = 0.01
    grad_clip: float = 1.0
    speed_weight: float = 1.0
    safe_weight: float = 8.0
    error_threshold: float = 0.25
    barrier_sharpness: float = 20.0
    vel_weight: float = 0.05
    rot_weight: float = 0.05  # paper Eq. 8 SO(3) geodesic term
    horizon_steps: int = 500


def make_ats_step(
    *,
    raw_env,
    policy_apply_fn: Callable,
    ref_poly_base,
    cfg: ATSTimeScaleConfig,
) -> Callable:
    """Paper-faithful closed-loop sensitivity ATS in beta = 1/alpha coordinates.

    Implements paper Eq. 8-11 (state_sens / action_sensitivity) directly via
    forward-mode AD: the per-step linearization of F is taken at the *real*
    rollout (x̄_k, ū_k); the per-step sensitivity
        S_{k+1} = A_k S_k + B_k du/dα,  S_0 = 0
    is propagated as a tangent of the state pytree; and the per-step error
    sensitivity dE_k/dα = ∂E/∂x · S_k + ∂E/∂x_ref · dx_ref/dα is read out as a
    JVP at the same anchor. The internal policy chain rule (∂π/∂o · ∂o/∂x and
    ∂π/∂o · ∂o/∂x_ref · ∂x_ref/∂α) is captured automatically by AD.

    Re-anchoring at every collected real state x̄_k keeps the linearization
    grounded in physical observations all the way to the horizon end, instead
    of accumulating drift from a single initial anchor.

    The expected ``rollout_buffer`` keys are produced by ``rollout_real_world``
    and flattened by ``flatten_rollout_to_buffer``: ``state_seq`` (EnvState
    pytree of length H), ``action_seq`` (H, 4), ``time_abs_seq`` (H,).
    """

    obs_low = jnp.asarray(raw_env.observation_space.low)
    obs_high = jnp.asarray(raw_env.observation_space.high)
    dt = raw_env.dt
    action_low = raw_env._action_low
    action_high = raw_env._action_high
    min_beta = 1.0 / float(cfg.max_time_scale)
    max_beta = 1.0 / float(cfg.min_time_scale)

    def _err_metric(qs, ref_pos, ref_vel, ref_quat_wxyz):
        from jax.scipy.spatial.transform import Rotation as _Rot

        pos_err = jnp.sum((qs.p - ref_pos) ** 2, axis=-1)
        vel_err = jnp.sum((qs.v - ref_vel) ** 2, axis=-1)
        q_ref_xyzw = jnp.concatenate([ref_quat_wxyz[1:], ref_quat_wxyz[:1]])
        R_ref = _Rot.from_quat(q_ref_xyzw).as_matrix()
        R_diff = qs.R.T @ R_ref
        rotvec = _Rot.from_matrix(R_diff).as_rotvec()
        rot_err = jnp.sum(rotvec ** 2, axis=-1)
        return jnp.sqrt(
            pos_err
            + cfg.vel_weight * vel_err
            + cfg.rot_weight * rot_err
            + 1e-9
        )

    @jax.jit
    def ats_step(policy_params, dynamics_params, rollout_buffer, current_alpha):
        current_beta = 1.0 / jnp.asarray(current_alpha, dtype=jnp.float32)

        state_seq = rollout_buffer["state_seq"]
        time_abs_seq = rollout_buffer["time_abs_seq"]
        horizon = time_abs_seq.shape[0]

        def potential_and_grad(beta):
            beta_c = jnp.clip(
                beta,
                jnp.asarray(min_beta, dtype=jnp.float32),
                jnp.asarray(max_beta, dtype=jnp.float32),
            )
            alpha_0 = 1.0 / beta_c

            # Full step closure: x_{k+1} = F(x, π(o(x, ref(α, t̄_k))); θ)
            def step_fn(x, alpha, t_bar):
                ref_poly_local, _ = ref_poly_base.with_time_scale(alpha).precompute(dt)
                ref_args_local = (ref_poly_local.ref_traj, alpha)
                obs_raw, _ = raw_env._get_obs(x, t_bar, ref_args_local)
                obs = normalize(obs_raw, obs_low, obs_high)
                action = jnp.clip(
                    policy_apply_fn(policy_params, obs), action_low, action_high
                )
                return raw_env.step_dynamics_only(x, action, dynamics_params)

            # Per-step error in (state, alpha): E_k = D(x, x_ref(α, t_next))
            def err_fn(x, alpha, t_next):
                ref_poly_local, _ = ref_poly_base.with_time_scale(alpha).precompute(dt)
                ref_args_local = (ref_poly_local.ref_traj, alpha)
                _, ref_info_next = raw_env._get_obs(x, t_next, ref_args_local)
                return _err_metric(
                    x.quadrotor_state,
                    ref_info_next.pos,
                    ref_info_next.vel,
                    ref_info_next.quat_wxyz,
                )

            # Initial sensitivity S_0 = 0 (zeros pytree of state shape).
            # JVP demands float0 tangents for integer/bool primals; constructing
            # zero tangents by hand lets us carry the sensitivity across the
            # scan without breaking the dtype contract.
            from jax import dtypes as _jdtypes

            def _zero_tangent(v):
                if jnp.issubdtype(v.dtype, jnp.integer) or jnp.issubdtype(v.dtype, jnp.bool_):
                    return jnp.zeros(v.shape, dtype=_jdtypes.float0)
                return jnp.zeros_like(v)

            x0 = jax.tree_util.tree_map(lambda v: v[0], state_seq)
            S0 = jax.tree_util.tree_map(_zero_tangent, x0)
            one = jnp.ones_like(alpha_0)

            def per_step(S_k, idx):
                x_bar_k = jax.tree_util.tree_map(lambda v: v[idx], state_seq)
                t_bar_k = time_abs_seq[idx]
                t_next_k = t_bar_k + dt

                # Tangent-linear sensitivity propagation:
                #   S_{k+1} = ∂step/∂x|_{(x̄_k, α_0)} · S_k + ∂step/∂α|_{(x̄_k, α_0)} · 1
                # which is exactly A_k S_k + B_k du/dα with A_k, B_k anchored at
                # the real rollout. The internal policy chain rule
                # (∂π/∂o · ∂o/∂x and ∂π/∂o · ∂o/∂x_ref · ∂x_ref/∂α) is captured
                # automatically by AD.
                _, S_next = jax.jvp(
                    lambda x, a: step_fn(x, a, t_bar_k),
                    (x_bar_k, alpha_0),
                    (S_k, one),
                )

                # Error sensitivity: linearize the error at the next *real*
                # anchor x̄_{k+1} (paper anchoring x̂_k(α_0) = x̄_k for all k).
                next_idx = jnp.minimum(idx + 1, horizon - 1)
                x_bar_next = jax.tree_util.tree_map(
                    lambda v: v[next_idx], state_seq
                )
                E_val, dE_dalpha = jax.jvp(
                    lambda x, a: err_fn(x, a, t_next_k),
                    (x_bar_next, alpha_0),
                    (S_next, one),
                )
                return S_next, (E_val, dE_dalpha)

            _, (err_traj, dE_dalpha_traj) = jax.lax.scan(
                per_step, S0, jnp.arange(horizon)
            )

            barrier_arg = err_traj - jnp.asarray(cfg.error_threshold, dtype=err_traj.dtype)
            barrier = jax.nn.softplus(cfg.barrier_sharpness * barrier_arg) / cfg.barrier_sharpness
            barrier_grad = jax.nn.sigmoid(cfg.barrier_sharpness * barrier_arg)

            speed_w = jnp.asarray(cfg.speed_weight, dtype=err_traj.dtype)
            safe_w = jnp.asarray(cfg.safe_weight, dtype=err_traj.dtype)

            # Continuous speed-weight attenuation.
            #
            # The paper's gradient
            #     dJ/dβ = -λ_speed + λ_safe · mean(Ψ'(E_k − E_th) · dE_k/dβ)
            # relies on the closed-loop sensitivity dE/dβ to translate "I'm
            # already over threshold" into a brake on β. When the residual
            # is still untrained, the linearization concludes that error is
            # *model-driven* rather than *speed-driven*, so dE/dβ ≈ 0 and
            # the speed term wins unchecked even at RMSE far above the
            # threshold (observed in v3 v0: RMSE = 0.85 m, α dropped 1.0 →
            # 0.69 in a single step).
            #
            # We attenuate the *incentive to speed up* by an observation-side
            # gating signal:
            #
            #     decay = stop_grad( 1 − mean(σ(s · (E_k − E_th))) )
            #
            # Design choices:
            # - σ(s·(E−E_th)) is exactly `barrier_grad`, the existing soft
            #   over-threshold indicator. Reusing it avoids a new
            #   hyperparameter — `barrier_sharpness` and `error_threshold`
            #   now govern both the safe term and the speed attenuation,
            #   keeping the two gates aligned by construction.
            # - mean(·) over the trajectory is the smoothly-measured
            #   *fraction* of the rollout that is over threshold. decay = 1
            #   when fully in-spec, decay = 0 when the whole rollout is over
            #   threshold, smooth in between. Pointwise-then-mean (rather
            #   than mean-then-sigmoid) penalizes any sub-window over
            #   threshold, which is the safer reading.
            # - stop_gradient declares the decay an *environment
            #   observation*, not a quantity the optimizer can manipulate.
            #   err_traj does depend on β through the reference evaluation
            #   in the JVP scan; without stop_gradient, β could either
            #   dilute its own incentive or pick up a wrong-sign correction
            #   via the chain rule through decay.
            #
            # Behavior over a training run: at iter 0 with an untrained
            # residual and high observed RMSE, decay ≈ 0 → β cannot
            # accelerate; once the residual closes the model gap and
            # tracking returns to spec, decay → 1 → the gradient recovers
            # the paper's pure speed-vs-safe trade-off.
            speed_decay = jax.lax.stop_gradient(1.0 - jnp.mean(barrier_grad))
            effective_speed_w = speed_w * speed_decay

            # J(β) = -(λ_speed · decay) · β + λ_safe · mean(Ψ(E_k - E_th))
            loss = -effective_speed_w * beta_c + safe_w * jnp.mean(barrier)

            # dJ/dβ = -(λ_speed · decay) + λ_safe · mean(Ψ' · dE_k/dβ),
            # where dE_k/dβ = (dα/dβ) · dE_k/dα = -α_0² · dE_k/dα. The decay
            # factor carries no gradient (stop_gradient above).
            dE_dbeta = -(alpha_0 ** 2) * dE_dalpha_traj
            grad_loss = -effective_speed_w + safe_w * jnp.mean(barrier_grad * dE_dbeta)
            return loss, grad_loss

        loss, grad = potential_and_grad(current_beta)
        grad = jnp.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        grad_clipped = jnp.clip(
            grad,
            -jnp.asarray(cfg.grad_clip, dtype=grad.dtype),
            jnp.asarray(cfg.grad_clip, dtype=grad.dtype),
        )
        next_beta = jnp.clip(
            current_beta - jnp.asarray(cfg.lr, dtype=grad.dtype) * grad_clipped,
            jnp.asarray(min_beta, dtype=grad.dtype),
            jnp.asarray(max_beta, dtype=grad.dtype),
        )
        next_alpha = 1.0 / next_beta
        return next_alpha, loss, grad

    return ats_step
