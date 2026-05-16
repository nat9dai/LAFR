"""Minimal jittable Box/Space — adapted from gymnax."""

from typing import Any, Union

import chex
import jax
import jax.numpy as jnp


class Space:
    """Minimal jittable abstract space."""

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        raise NotImplementedError

    def contains(self, x: jnp.int_) -> Any:
        raise NotImplementedError


class Box(Space):
    """Box-shaped continuous space."""

    def __init__(
        self,
        low: Union[jnp.ndarray, float],
        high: Union[jnp.ndarray, float],
        shape: Any,
        dtype: jnp.dtype = jnp.float32,
    ):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        return jax.random.uniform(
            rng, shape=self.shape, minval=self.low, maxval=self.high
        ).astype(self.dtype)

    def contains(self, x: jnp.int_) -> jnp.ndarray:
        return jnp.logical_and(jnp.all(x >= self.low), jnp.all(x <= self.high))

    def __repr__(self):
        return f"Box({self.low}, {self.high}, {self.shape}, {self.dtype})"
