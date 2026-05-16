"""Tests for the tracking environment."""
import jax.numpy as jnp


def test_tracking_reset(tracking_env, rng_key):
    state, obs = tracking_env.reset(rng_key)
    assert obs.shape == tracking_env.observation_space.shape
    assert not jnp.any(jnp.isnan(obs))


def test_tracking_step(tracking_env, rng_key, empty_res_params):
    state, _ = tracking_env.reset(rng_key)
    trans = tracking_env._step(state, jnp.zeros(4), empty_res_params, rng_key)
    assert trans.obs.shape == tracking_env.observation_space.shape
    assert not jnp.any(jnp.isnan(trans.obs))


def test_action_space(tracking_env):
    assert jnp.all(tracking_env.action_space.low < tracking_env.action_space.high)
    assert tracking_env.action_space.shape == (4,)
