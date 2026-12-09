"""Residual for the acc-level point mass (lafr.objects.point_mass).

Input : [v, a, cos/sin psi, a_cmd, cos/sin psi_cmd] = 13 dims. No position: the dynamics do not depend on
        where the drone is, and a position input tied the residual to the training path (its OOD gate shut it
        off 0.5 m above the figure-8 altitude).
Output: a_res (3, m/s^2) and a yaw-rate residual (1, rad/s), inside the integrator
Loss  : AD through point_mass_rk4 on the next velocity and the wrapped next heading, plus spectral norm
Dataset columns: p(3) | v(3) | a(3) | psi | a_cmd(3) | psi_cmd | v_meas(3) | psi_meas [| dt]
"""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from lafr.modules.residual_module import (
    ParallelResidualModuleMLP,
    _spectral_norm_sum,
    ood_input_gate,
    vmap_compute_residual,
)

_NORMED = {"v": slice(3, 6), "a": slice(6, 9), "a_cmd": slice(10, 13)}
_OOD = {"input_dist_threshold": 9.0, "input_dist_sharpness": 2.0}


def _features(m, s, v, a, psi, a_cmd, psi_cmd, xp=jnp):
    n = lambda k, x: (x - m[k]) / s[k]
    return xp.concatenate([n("v", v), n("a", a), xp.stack([xp.cos(psi), xp.sin(psi)], -1),
                           n("a_cmd", a_cmd), xp.stack([xp.cos(psi_cmd), xp.sin(psi_cmd)], -1)], -1)


def acc_residual(net_params, p, v, a, psi, a_cmd, psi_cmd):
    """Ensemble-mean (a_res (3,), r_res ()) for one state, OOD-gated as ParallelResidualModuleMLP; p is unused."""
    st = net_params["norm_stats"]
    x = _features(st["X_mean"], st["X_std"], v, a, psi, a_cmd, psi_cmd)[None]
    y = vmap_compute_residual(net_params["model_params"], x)
    gate = ood_input_gate(x, threshold=_OOD["input_dist_threshold"], sharpness=_OOD["input_dist_sharpness"])
    return jnp.mean(y["a_res"], axis=0)[0] * gate, jnp.mean(y["omega_res"], axis=0)[0, 0] * gate


def _acc_loss(preds, raw, dt, params, spectral_lambda, k_a, k_psi):
    from lafr.objects.point_mass import PointMassState, point_mass_rk4
    from lafr.online_learning.sitl_flight import wrap

    dts = raw["dt"][..., 0] if "dt" in raw else jnp.full(preds["a_res"].shape[0], dt)

    def step_one(p, v, a, psi, a_cmd, psi_cmd, a_res, r_res, dt_i):
        s = point_mass_rk4(PointMassState(p, v, a, psi), a_cmd, psi_cmd, jnp.asarray(k_a), k_psi, dt_i,
                           lambda *_: (a_res, r_res))
        return s.v, s.psi

    v_hat, psi_hat = jax.vmap(step_one)(raw["p"], raw["v"], raw["a"], raw["psi"][:, 0], raw["a_cmd"],
                                        raw["psi_cmd"][:, 0], preds["a_res"], preds["omega_res"][:, 0], dts)
    loss_v = jnp.mean(jnp.sum((v_hat - raw["v_kp1"]) ** 2, axis=-1))
    loss_psi = jnp.mean(wrap(psi_hat - raw["psi_kp1"][:, 0], jnp) ** 2)
    loss_spec = spectral_lambda * _spectral_norm_sum(params)
    return loss_v + loss_psi + loss_spec, {"loss_v": loss_v, "loss_psi": loss_psi, "loss_spec": loss_spec}


@lru_cache(maxsize=None)
def _acc_loss_fn(k_a: tuple, k_psi: float):
    # One object per lag-rate pair so the jitted train step (loss is a static arg) is compiled once.
    return partial(_acc_loss, k_a=k_a, k_psi=k_psi)


class AccResidualModuleMLP(ParallelResidualModuleMLP):
    input_dim = 13
    expected_dataset_dim = 18
    w_dim = 1

    def __init__(self, *args, lag_rates, **kwargs):
        """lag_rates: (k_a (3,) or scalar, k_psi) [1/s] of the nominal point mass the residual corrects."""
        super().__init__(*args, **kwargs)
        k_a, k_psi = lag_rates
        self.loss_fn = _acc_loss_fn(tuple(float(k) for k in np.broadcast_to(k_a, 3)), float(k_psi))

    def dataset_preprocess(self, quiet=False):
        d = self.dataset
        cols = {"p": d[:, 0:3], "v": d[:, 3:6], "a": d[:, 6:9], "psi": d[:, 9:10], "a_cmd": d[:, 10:13],
                "psi_cmd": d[:, 13:14], "v_kp1": d[:, 14:17], "psi_kp1": d[:, 17:18]}
        if d.shape[1] == self.expected_dataset_dim + 1:
            cols["dt"] = d[:, 18:19]
        mean = {k: d[:, sl].mean(axis=0) for k, sl in _NORMED.items()}
        std = {k: np.where(d[:, sl].std(axis=0) < 1e-8, 1.0, d[:, sl].std(axis=0)) for k, sl in _NORMED.items()}
        X = _features(mean, std, cols["v"], cols["a"], cols["psi"][:, 0], cols["a_cmd"],
                      cols["psi_cmd"][:, 0], np)
        self.dataset_dict = {"X": X, "y_dict": cols}
        self.norm_stats = {"X_mean": mean, "X_std": std, "y_mean": {}, "y_std": {}}
