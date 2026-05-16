import chex
import jax.numpy as jnp
import jax.random as jrandom
import jax.scipy.spatial.transform as transform


def random_rotation(
    key: chex.PRNGKey, yaw_scale: float, pitch_scale: float, roll_scale: float
) -> transform.Rotation:
    key_yaw, key_pitch, key_roll = jrandom.split(key, 3)
    yaw = yaw_scale * jrandom.uniform(key_yaw, minval=-jnp.pi, maxval=jnp.pi)
    pitch = pitch_scale * jrandom.uniform(key_pitch, minval=-jnp.pi, maxval=jnp.pi)
    roll = roll_scale * jrandom.uniform(key_roll, minval=-jnp.pi, maxval=jnp.pi)
    return transform.Rotation.from_euler("zyx", jnp.array([yaw, pitch, roll]))
