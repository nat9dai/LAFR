"""Residual MLP for the hybrid quadrotor ODE (paper Eq. 1-5).

Input feature  : zeta = [p(3), vec(R)(9), v(3), c(1), omega(3)]   = 19 dims
Output         : a_res(3, m/s^2), omega_res(3, rad/s)
Training loss  : AD-through-Lie-group-RK4 (paper Eq. 5):
                 L = mean ||v_hat - v_meas||^2
                   + mean ||Log(R_hat^T R_meas)||^2
                   + spectral_lambda * sum_l ||W_l||_sigma
"""
from functools import lru_cache, partial

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax.training.train_state import TrainState
from jax import tree_util
from jax.scipy.spatial.transform import Rotation
from orbax.checkpoint import PyTreeCheckpointer

import warnings

warnings.filterwarnings(
    "ignore",
    message="Couldn't find sharding info under RestoreArgs.*",
    category=UserWarning,
    module="orbax.checkpoint.type_handlers",
)


_INPUT_DIM = 3 + 9 + 3 + 1 + 3                  # zeta
_DATASET_DIM = _INPUT_DIM + 3 + 9               # zeta | v_meas | R_meas


class ResidualMLP(nn.Module):
    """Two-head MLP returning (a_res, omega_res) for the hybrid ODE; w_dim = 1 at the acc level (yaw rate)."""

    w_dim: int = 3
    hidden_dim: int = 32
    num_hidden_layers: int = 1
    head_hidden_dim: int = 16
    num_head_layers: int = 1
    activation: callable = nn.gelu

    @nn.compact
    def __call__(self, x):
        h = x
        for i in range(self.num_hidden_layers):
            h = nn.Dense(self.hidden_dim, name=f"backbone_dense_{i}")(h)
            h = self.activation(h)

        a_h = h
        for j in range(self.num_head_layers):
            a_h = nn.Dense(self.head_hidden_dim, name=f"a_head_dense_{j}")(a_h)
            a_h = self.activation(a_h)
        a_out = nn.Dense(3, name="a_head_out")(a_h)

        w_h = h
        for j in range(self.num_head_layers):
            w_h = nn.Dense(self.head_hidden_dim, name=f"w_head_dense_{j}")(w_h)
            w_h = self.activation(w_h)
        w_out = nn.Dense(self.w_dim, name="w_head_out")(w_h)

        return {"a_res": a_out, "omega_res": w_out}


def _apply_residual_model(variables, x):
    return ResidualMLP(w_dim=variables["params"]["w_head_out"]["kernel"].shape[-1]).apply(variables, x)


@lru_cache(maxsize=8)
def _cached_adamw_tx(learning_rate: float):
    return optax.adamw(
        learning_rate=learning_rate,
        weight_decay=1e-2,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
    )


class ParallelResidualModuleMLP:
    input_dim = _INPUT_DIM
    expected_dataset_dim = _DATASET_DIM
    w_dim = 3

    def __init__(
        self,
        hyperparams: dict = None,
        seed=73,
        num_models: int = 10,
        ood_config: dict = None,
    ):
        self.loss_fn = _loss
        self.ckptr = PyTreeCheckpointer()

        print("-" * 80)
        if hyperparams is None:
            print("[RESIDUAL MODULE MLP] Using default hyperparameters")
            self.hyperparams = {
                "learning_rate": 1e-2,
                "epochs": 2000,
                "batch_size": 64,
                "eval_every": 100,
                "dt": 0.02,
                "spectral_lambda": 1.0e-4,
            }
        else:
            print("[RESIDUAL MODULE MLP] Using custom hyperparameters")
            self.hyperparams = hyperparams

        self.num_models = num_models
        key = jax.random.PRNGKey(seed)

        # ---- OOD configuration -----------------------------------------------
        # ood_lambda    : L2 output regularization weight during training.
        #                 0.0 = disabled.  Typical range: 0.01 - 0.1.
        # ensemble_var_threshold : normalized ensemble variance above which output
        #                 is suppressed at inference.  ~1.0 is a good starting point.
        # ensemble_sharpness     : steepness of the ensemble gate sigmoid.
        # input_dist_threshold   : mean(x_norm^2) above which input is considered OOD.
        #                 9.0 ~ (3 sigma)^2 is a natural 3-sigma boundary.
        # input_dist_sharpness   : steepness of the input-distance gate sigmoid.
        default_ood_config = {
            "ood_lambda": 0.05,
            "ensemble_var_threshold": 1.0,
            "ensemble_sharpness": 5.0,
            "input_dist_threshold": 9.0,
            "input_dist_sharpness": 2.0,
        }
        if ood_config is not None:
            default_ood_config.update(ood_config)
        self.ood_config = default_ood_config
        print(f"[RESIDUAL MODULE MLP] OOD config: {self.ood_config}")
        key, self.key_inference = jax.random.split(key)

        key_batch = jax.random.split(key, num_models)
        init_train_keys_batch = jax.vmap(lambda k: jax.random.split(k))(key_batch)
        self.key_init = init_train_keys_batch[:, 0, :]
        self.key_train = init_train_keys_batch[:, 1, :]

        self.model = ResidualMLP(w_dim=self.w_dim)
        dummy_input = jnp.ones((1, self.input_dim))

        def init_fn(key_init):
            return self.model.init(key_init, dummy_input)["params"]

        self.model_params = jax.vmap(init_fn)(self.key_init)
        print(f"[RESIDUAL MODULE MLP] Initialized {num_models} MLP models via vmap")

        self.usable_model = False

        self.dataset = None
        self.test_dataset = None

        self.dataset_dict = {}
        self.val_dataset_dict = {}
        self.test_dataset_dict = {}

        self.norm_stats = None

        self.losses = []

    def dataset_preprocess(self, quiet=False):
        """Normalize the 31-column dataset and split into integrator inputs/targets.

        Layout: ``p(3) | vec_R(9) | v(3) | c(1) | omega(3) | v_meas(3) | R_meas_flat(9)``,
        plus an optional 32nd column: the transition's measured dt [s].
        Inputs are normalized per-dim except vec_R, which is left raw (already
        bounded on SO(3)). Targets v_meas, R_meas are kept in physical units;
        the AD-through-integrator loss defines the discrepancy in metric space.
        """
        assert self.dataset is not None, "Dataset not loaded. Call set_dataset first."

        X_mean, X_std = {}, {}

        def _norm(name, data):
            X_mean[name] = data.mean(axis=0)
            std = data.std(axis=0)
            X_std[name] = np.where(std < 1e-8, 1.0, std)
            return (data - X_mean[name]) / X_std[name]

        d = self.dataset
        p_raw = d[:, 0:3]
        vec_R = d[:, 3:12]
        v_raw = d[:, 12:15]
        c_raw = d[:, 15:16]
        omega_raw = d[:, 16:19]
        v_meas = d[:, 19:22]
        R_meas_flat = d[:, 22:31]

        p_norm = _norm("p", p_raw)
        v_norm = _norm("v", v_raw)
        thrust_norm = _norm("thrust", c_raw)
        bodyrates_norm = _norm("bodyrates", omega_raw)

        X = np.concatenate([p_norm, vec_R, v_norm, thrust_norm, bodyrates_norm], axis=1)

        y_dict = {
            "p_k": p_raw,
            "R_k": vec_R,
            "v_k": v_raw,
            "c_k": c_raw,
            "omega_k": omega_raw,
            "v_kp1": v_meas,
            "R_kp1_flat": R_meas_flat,
        }
        if d.shape[1] == 32:
            y_dict["dt"] = d[:, 31:32]

        self.dataset_dict = {"X": X, "y_dict": y_dict}
        self.norm_stats = {
            "X_mean": X_mean,
            "X_std": X_std,
            "y_mean": {},
            "y_std": {},
        }

        if self.test_dataset is not None:
            t = self.test_dataset
            p_t = (t[:, 0:3] - X_mean["p"]) / X_std["p"]
            vR_t = t[:, 3:12]
            v_t = (t[:, 12:15] - X_mean["v"]) / X_std["v"]
            c_t = (t[:, 15:16] - X_mean["thrust"]) / X_std["thrust"]
            w_t = (t[:, 16:19] - X_mean["bodyrates"]) / X_std["bodyrates"]
            X_test = np.concatenate([p_t, vR_t, v_t, c_t, w_t], axis=1)
            self.test_dataset_dict = {
                "X": X_test,
                "y_dict": {
                    "p_k": t[:, 0:3],
                    "R_k": t[:, 3:12],
                    "v_k": t[:, 12:15],
                    "c_k": t[:, 15:16],
                    "omega_k": t[:, 16:19],
                    "v_kp1": t[:, 19:22],
                    "R_kp1_flat": t[:, 22:31],
                },
            }

        if not quiet:
            print("-" * 80)
            print("[RESIDUAL MODULE MLP] Dataset preprocess complete.")

    def train(self, quiet=False):
        """Train the residual MLP ensemble (paper Eq. 5)."""
        learning_rate = self.hyperparams["learning_rate"]
        epochs = self.hyperparams["epochs"]
        batch_size = self.hyperparams["batch_size"]
        eval_every = self.hyperparams["eval_every"]
        dt_train = float(self.hyperparams.get("dt", 0.02))
        spec_lam = float(self.hyperparams.get("spectral_lambda", 1.0e-4))

        self.losses = []

        self.dataset_preprocess(quiet=quiet)
        X, y_dict = self.dataset_dict["X"], self.dataset_dict["y_dict"]
        num_train = X.shape[0]
        batch_size = min(batch_size, num_train)

        tx = _cached_adamw_tx(float(learning_rate))

        def create_train_state(params):
            return TrainState.create(apply_fn=_apply_residual_model, params=params, tx=tx)

        train_state = jax.vmap(create_train_state)(self.model_params)

        print("-" * 80)
        print(f"[RESIDUAL MODULE MLP] Training start for {self.num_models} models:")
        start = time.time()

        def sample_indices(key):
            return jax.random.choice(key, num_train, (batch_size,), replace=False)

        for epoch in range(epochs + 1):
            init_train_keys_batch = jax.vmap(jax.random.split)(self.key_train)
            self.key_train = init_train_keys_batch[:, 0, :]
            subkey = init_train_keys_batch[:, 1, :]
            idx = jax.vmap(sample_indices)(subkey)
            x_batch = X[idx, :]
            y_batch = tree_util.tree_map(lambda v: v[idx, :], y_dict)

            train_state, loss_batch, loss_dict_batch = vmap_train_step(
                train_state, x_batch, y_batch, dt_train, spec_lam, self.loss_fn,
            )

            if epoch % eval_every == 0:
                self.losses.append(loss_batch)
                avg = tree_util.tree_map(jnp.mean, loss_dict_batch)
                if not quiet:
                    print(f"Epoch {epoch}/{epochs} | Loss: {jnp.mean(loss_batch):.4f}"
                          + "".join(f" | {k}: {v:.4f}" for k, v in avg.items()))

        loss_batch.block_until_ready()
        end = time.time()

        if self.test_dataset is not None:
            test_loss, _ = vmap_eval_step(
                train_state,
                self.test_dataset_dict["X"],
                self.test_dataset_dict["y_dict"],
                dt_train,
                spec_lam,
                self.loss_fn,
            )
            print(f"[RESIDUAL MODULE MLP] Average Test loss: {jnp.mean(test_loss):.4f}")

        print(
            f"[RESIDUAL MODULE MLP] Training done in {end - start:.2f}s,"
            f" final loss {jnp.mean(self.losses[-1]):.4f}"
        )

        self.model_params = train_state.params
        self.usable_model = True

    def compute_residual(self, p, R, v, thrust, bodyrates):
        """Stage callback for the Lie-group integrator: returns (a_res, omega_res).

        Inputs are raw (un-normalized); we apply training-time per-dim
        normalization before forwarding to the MLP, then ensemble-mean the
        outputs (no de-norm: targets are physical units).
        """
        assert self.usable_model

        p_norm = (p - self.norm_stats["X_mean"]["p"]) / self.norm_stats["X_std"]["p"]
        v_norm = (v - self.norm_stats["X_mean"]["v"]) / self.norm_stats["X_std"]["v"]
        thrust_arr = jnp.atleast_1d(thrust)
        c_norm = (thrust_arr - self.norm_stats["X_mean"]["thrust"]) / self.norm_stats["X_std"]["thrust"]
        omega_norm = (bodyrates - self.norm_stats["X_mean"]["bodyrates"]) / self.norm_stats["X_std"]["bodyrates"]
        vec_R = R.reshape(-1)

        input_arr = jnp.concatenate([p_norm, vec_R, v_norm, c_norm, omega_norm])
        input_jnp = jnp.expand_dims(input_arr, axis=0)

        y_batch = vmap_compute_residual(self.model_params, input_jnp)
        gate_in = ood_input_gate(
            input_jnp,
            threshold=self.ood_config["input_dist_threshold"],
            sharpness=self.ood_config["input_dist_sharpness"],
        )
        a_res = jnp.squeeze(jnp.mean(y_batch["a_res"], axis=0)) * gate_in
        omega_res = jnp.squeeze(jnp.mean(y_batch["omega_res"], axis=0)) * gate_in
        return a_res, omega_res

    def load_model_params_from_dict(self, restore_dict):
        self.model_params = restore_dict["model_params"]
        self.norm_stats = restore_dict["norm_stats"]
        self.usable_model = True

    def set_dataset(self, dataset: np.ndarray, test_dataset=None, quiet=False):
        assert isinstance(dataset, np.ndarray) and dataset.ndim == 2
        assert dataset.shape[1] in (self.expected_dataset_dim, self.expected_dataset_dim + 1), (
            f"Dataset shape {dataset.shape} does not match expected {self.expected_dataset_dim} (+1 dt column)"
        )
        self.dataset = dataset
        if not quiet:
            print("[RESIDUAL MODULE MLP] Train dataset set.")

        if test_dataset is not None:
            assert isinstance(test_dataset, np.ndarray) and test_dataset.ndim == 2
            assert test_dataset.shape[1] == dataset.shape[1]
            self.test_dataset = test_dataset
            print("[RESIDUAL MODULE MLP] Test dataset set.")


def ood_input_gate(
    x_norm: jnp.ndarray, threshold: float = 9.0, sharpness: float = 2.0
) -> jnp.ndarray:
    """Soft gate in [0, 1] based on normalized input distance from training
    data. Default threshold = 9.0 ~ (3-sigma)² per feature."""
    mean_sq = jnp.mean(x_norm**2)
    return jax.nn.sigmoid(-sharpness * (mean_sq - threshold))


################################ TRAINING UTILS ################################

def _spectral_norm_sum(params):
    """Sum of spectral norms of all 2-D kernels under ``params`` (paper Eq. 5)."""
    leaves = jax.tree_util.tree_leaves(params)
    total = jnp.array(0.0)
    for leaf in leaves:
        if leaf.ndim == 2:
            sigma = jnp.linalg.svd(leaf, full_matrices=False, compute_uv=False)[0]
            total = total + sigma
    return total


def _loss(preds, raw_inputs, dt, params, spectral_lambda):
    """AD-through-Lie-group-integrator loss (paper Eq. 5).

    preds: {"a_res": (B,3), "omega_res": (B,3)} -- physical units (m/s^2, rad/s).
    raw_inputs: dict with raw integrator inputs (p_k, R_k, v_k, c_k, omega_k)
                and measurements (v_kp1, R_kp1_flat).
    """
    # Deferred import to break the residual_module <-> objects.__init__ cycle.
    from lafr.objects.quadrotor_dynamics import quadrotor_dyn_rk4

    a_res = preds["a_res"]
    omega_res = preds["omega_res"]
    # Per-transition dt when measured (SITL/real sensors are not on a 20 ms grid).
    dts = raw_inputs["dt"][..., 0] if "dt" in raw_inputs else jnp.full(a_res.shape[0], dt)

    p_k = raw_inputs["p_k"]
    R_k = raw_inputs["R_k"].reshape(-1, 3, 3)
    v_k = raw_inputs["v_k"]
    c_k = raw_inputs["c_k"][..., 0]
    omega_k = raw_inputs["omega_k"]
    v_meas = raw_inputs["v_kp1"]
    R_meas = raw_inputs["R_kp1_flat"].reshape(-1, 3, 3)

    g_world = jnp.array([0.0, 0.0, -9.81])

    def step_one(p, R, v, a_res_i, w_res_i, c_i, w_cmd_i, dt_i):
        def a_fn(p_s, R_s, v_s):
            return g_world + R_s @ jnp.array([0.0, 0.0, c_i]) + a_res_i

        def omega_fn(p_s, R_s, v_s):
            return w_cmd_i + w_res_i

        return quadrotor_dyn_rk4(p, R, v, a_fn, omega_fn, dt_i)

    p_hat, R_hat, v_hat = jax.vmap(step_one)(
        p_k, R_k, v_k, a_res, omega_res, c_k, omega_k, dts
    )

    loss_v = jnp.mean(jnp.sum((v_hat - v_meas) ** 2, axis=-1))
    R_diff = jnp.einsum("bji,bjk->bik", R_hat, R_meas)  # R_hat^T R_meas
    rotvec = Rotation.from_matrix(R_diff).as_rotvec()
    loss_R = jnp.mean(jnp.sum(rotvec ** 2, axis=-1))
    loss_spec = spectral_lambda * _spectral_norm_sum(params)
    loss = loss_v + loss_R + loss_spec

    return loss, {"loss_v": loss_v, "loss_R": loss_R, "loss_spec": loss_spec}


@partial(jax.jit, static_argnames=("spectral_lambda", "loss"))
def train_step(state: TrainState, x_batch, y_batch, dt, spectral_lambda: float, loss=_loss):
    def loss_fn(params):
        preds = state.apply_fn({"params": params}, x_batch)
        return loss(preds, y_batch, dt, params, spectral_lambda)

    (loss_val, loss_dict), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    return state.apply_gradients(grads=grads), loss_val, loss_dict


@partial(jax.jit, static_argnames=("spectral_lambda", "loss"))
def eval_step(state: TrainState, x, y, dt, spectral_lambda: float, loss=_loss):
    preds = state.apply_fn({"params": state.params}, x)
    return loss(preds, y, dt, state.params, spectral_lambda)


def vmap_train_step(state, x, y, dt, spectral_lambda, loss=_loss):
    return jax.vmap(lambda s, xb, yb: train_step(s, xb, yb, dt, spectral_lambda, loss))(state, x, y)


def vmap_eval_step(state, x, y, dt, spectral_lambda, loss=_loss):
    return jax.vmap(lambda s: eval_step(s, x, y, dt, spectral_lambda, loss))(state)


def apply_fn_wrapper(params, X):
    return ResidualMLP(w_dim=params["w_head_out"]["kernel"].shape[-1]).apply({"params": params}, X)


@partial(jax.vmap, in_axes=(0, None))
def vmap_compute_residual(params, input_X_batch):
    return apply_fn_wrapper(params, input_X_batch)
