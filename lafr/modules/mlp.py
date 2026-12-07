from typing import Union

import jax.numpy as jnp
from flax import linen as nn


class MLP(nn.Module):
    """Multi-Layer Perceptron with variance-scaling init."""

    feature_list: list
    nonlinearity: callable = nn.relu
    initial_scale: float = 1.0
    action_bias: Union[float, jnp.ndarray] = 0.0

    @nn.compact
    def __call__(self, x):
        for feature in self.feature_list[1:-1]:
            x = nn.Dense(
                feature,
                kernel_init=nn.initializers.variance_scaling(
                    self.initial_scale, mode="fan_avg", distribution="normal"
                ),
                bias_init=nn.initializers.zeros,
            )(x)
            x = self.nonlinearity(x)
        x = nn.Dense(
            self.feature_list[-1],
            kernel_init=nn.initializers.variance_scaling(
                self.initial_scale, mode="fan_avg", distribution="normal"
            ),
            bias_init=nn.initializers.zeros,
        )(x)
        return x + self.action_bias


def add_output_bias(params, bias):
    """Shift the last Dense layer's bias by `bias`, e.g. so a fresh policy starts at hover thrust."""
    layers = dict(params["params"])
    last = f"Dense_{len(layers) - 1}"
    layers[last] = {**layers[last], "bias": layers[last]["bias"] + bias}
    return {**params, "params": layers}
