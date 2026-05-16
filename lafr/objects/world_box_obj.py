import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
from lafr.utils.pytrees import field_jnp


@jdc.pytree_dataclass
class WorldBox:
    """Axis-aligned world bounding box."""

    min: jnp.array = field_jnp([-10.0, -10.0, -10.0])
    max: jnp.array = field_jnp([10.0, 10.0, 10.0])

    def contains(self, x: jnp.array) -> jax.Array:
        return jnp.logical_and(jnp.all(x >= self.min), jnp.all(x <= self.max))
