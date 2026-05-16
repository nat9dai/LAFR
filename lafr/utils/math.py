import jax.numpy as jnp


def skew(v: jnp.ndarray) -> jnp.ndarray:
    """Returns the skew symmetric matrix of a 3D vector."""
    return jnp.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rotation_matrix_from_vector(v):
    eps = 1e-5
    K = skew(v)
    theta = jnp.linalg.norm(jnp.abs(v) + eps)
    I = jnp.eye(3)
    K2 = K @ K
    sin_term = jnp.sin(theta) / theta
    cos_term = (1 - jnp.cos(theta)) / (theta**2)
    return I + sin_term * K + cos_term * K2


def smooth_l1(x, delta=1.0):
    """Smoothed l1 norm: quadratic below `delta`, linear above."""
    abs_errors = jnp.linalg.norm(x + 1e-6)
    quadratic = jnp.minimum(abs_errors, delta)
    linear = abs_errors - quadratic
    return 0.5 * quadratic**2 + delta * linear


def normalize(a, a_min, a_max):
    """Maps `a` from [a_min, a_max] to [-1, 1]."""
    return 2 * (a - a_min) / (a_max - a_min) - 1
