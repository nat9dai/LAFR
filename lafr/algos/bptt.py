"""BPTT training pipeline for quadrotor trajectory tracking with JAX/Flax."""

from __future__ import annotations

import time
from functools import partial
from typing import NamedTuple, Optional

import chex
import jax
import jax.numpy as jnp
from flax.core import FrozenDict
from flax.training.train_state import TrainState
from lafr.envs.env_base import Env, EnvState
from lafr.objects import ReferencePolyTrajBase
from rich.console import Console

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NUM_EPOCHS_PER_CALLBACK: int = 10

__all__ = [
    "NUM_EPOCHS_PER_CALLBACK",
    "RunnerState",
    "log_training_progress",
    "train_bptt",
    "tree_abs_max",
]

# Set to False before deployment to eliminate all timing overhead.
# When False, every jax.debug.callback for timing becomes a no-op at
# trace time, so zero cost is paid inside JIT-compiled code.
ENABLE_PROFILING: bool = True
ENABLE_PROGRESS_LOGGING: bool = True


# ---------------------------------------------------------------------------
# Host-side timing utility (works inside @jax.jit via jax.debug.callback)
# ---------------------------------------------------------------------------
class _SectionTimer:
    """
    Lightweight wall-clock timer driven by ``jax.debug.callback``.

    All methods are no-ops when ``ENABLE_PROFILING`` is ``False``, so the
    ``jax.debug.callback`` calls that reference them are never even traced
    (see ``_prof_tick`` / ``_prof_tock`` helpers below).
    """

    def __init__(self):
        self._starts: dict[str, float] = {}

    def tick(self, label) -> None:
        self._starts[str(label)] = time.time()

    def tock(self, label) -> None:
        label = str(label)
        self._starts.pop(label, None)


# Module-level singleton so all callbacks share the same start-time dict
_timer = _SectionTimer()


def _prof_tick(label: str) -> None:
    """Insert a timer-start callback only when profiling is enabled."""
    if ENABLE_PROFILING:
        jax.debug.callback(_timer.tick, label)


def _prof_tock(label: str) -> None:
    """Insert a timer-stop callback only when profiling is enabled."""
    if ENABLE_PROFILING:
        jax.debug.callback(_timer.tock, label)


class _InferenceLatencyTracker:
    """
    Accumulates per-call policy inference durations on the host side.

    Designed to be driven by ``jax.debug.callback`` from within JIT-compiled
    ``jax.lax.scan`` loops.  ``report_and_reset`` prints the average latency
    and clears the buffer — call it every ``NUM_EPOCHS_PER_CALLBACK`` epochs
    to get a low-frequency running average.

    Note: because ``jax.debug.callback`` fires on the host while device work
    may still be in flight, the measured values represent *dispatch* latency
    rather than true device-inclusive latency.  This is still useful for
    tracking relative changes across training.
    """

    def __init__(self):
        self._t0: float = 0.0
        self._durations: list[float] = []

    def start(self, *_args) -> None:
        """Record the start time of a single inference call."""
        self._t0 = time.time()

    def stop(self, *_args) -> None:
        """Record the end time and append the duration."""
        self._durations.append(time.time() - self._t0)

    def report_and_reset(self, *_args) -> None:
        """Print average latency and clear the accumulator."""
        if not self._durations:
            return
        n = len(self._durations)
        avg_us = sum(self._durations) / n * 1e6
        min_us = min(self._durations) * 1e6
        max_us = max(self._durations) * 1e6
        self._durations.clear()
        print(
            f"[TIMER] policy_inference avg: {avg_us:.1f} µs/call "
            f"(min: {min_us:.1f}, max: {max_us:.1f}, n={n})"
        )


_inference_tracker = _InferenceLatencyTracker()


class _EpochStatsTracker:
    """
    Accumulates per-epoch forward+backward pass durations and reports
    average FPS and gradient computation time periodically.
    """

    def __init__(self):
        self._fwd_bwd_times: list[float] = []
        self._t0: float = 0.0

    def start(self, *_args) -> None:
        self._t0 = time.time()

    def stop(self, dep) -> None:
        # dep is a device array whose data dependency ensures this callback
        # fires only after the forward+backward pass has actually completed.
        self._fwd_bwd_times.append(time.time() - self._t0)

    def get_and_reset(self) -> tuple[float, int] | None:
        """Return (avg_fwd_bwd_s, n) and clear, or None if empty."""
        if not self._fwd_bwd_times:
            return None
        n = len(self._fwd_bwd_times)
        avg_s = sum(self._fwd_bwd_times) / n
        self._fwd_bwd_times.clear()
        return avg_s, n


_epoch_stats_tracker = _EpochStatsTracker()


def _prof_infer_start() -> None:
    """Mark the start of a single policy forward pass (gated by ENABLE_PROFILING)."""
    if ENABLE_PROFILING:
        jax.debug.callback(_inference_tracker.start)


def _prof_infer_stop() -> None:
    """Mark the end of a single policy forward pass (gated by ENABLE_PROFILING)."""
    if ENABLE_PROFILING:
        jax.debug.callback(_inference_tracker.stop)



# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def tree_abs_max(tree) -> jax.Array:
    """Return max(|x|) across every leaf of a pytree."""
    return jnp.array(0.0) if not (leaves := jax.tree_util.tree_leaves(tree)) else \
        jnp.max(jnp.stack([jnp.max(jnp.abs(leaf)) for leaf in leaves]))


# ---------------------------------------------------------------------------
# Debug / progress callbacks (rich-formatted, with ASCII loss chart)
# ---------------------------------------------------------------------------
_console = Console(highlight=False)

_BLOCK_CHARS = " ▁▂▃▄▅▆▇█"
_CHART_WIDTH = 60
_CHART_HEIGHT = 8

_loss_history: list[float] = []


def _downsample(values: list[float], width: int) -> list[float]:
    """Downsample values to exactly `width` points using bucket averaging."""
    n = len(values)
    if n <= width:
        return values
    out = []
    for i in range(width):
        lo_idx = i * n // width
        hi_idx = (i + 1) * n // width
        bucket = values[lo_idx:hi_idx]
        out.append(sum(bucket) / len(bucket))
    return out


def _block_chart(values: list[float], current: float,
                 width: int = _CHART_WIDTH,
                 height: int = _CHART_HEIGHT) -> list[str]:
    """Render an area chart using block characters, with min/max labels
    and a current-value annotation at the right edge."""
    vals = _downsample(values, width)
    lo, hi = min(vals), max(vals)
    rng = hi - lo if hi != lo else 1.0
    scaled = [(v - lo) / rng * height for v in vals]

    cur_scaled = (current - lo) / rng * height
    cur_row = min(max(int(cur_scaled), 0), height - 1)
    cur_label = f" {current:.3f}"

    label_hi = f"{hi:>8.3f} "
    label_lo = f"{lo:>8.3f} "
    label_pad = " " * len(label_hi)

    lines = []
    for row in range(height - 1, -1, -1):
        bar = ""
        for s in scaled:
            fill = s - row
            if fill <= 0:
                bar += " "
            elif fill >= 1:
                bar += "█"
            else:
                bar += _BLOCK_CHARS[min(int(fill * 8), 8)]
        if row == height - 1:
            line = label_hi + bar
        elif row == 0:
            line = label_lo + bar
        else:
            line = label_pad + bar
        if row == cur_row:
            line += f"[bold yellow]◀{cur_label}[/bold yellow]"
        lines.append(line)
    return lines


def _print_training_progress(data):
    """Host-side callback: print one compact training-progress block."""
    from rich.panel import Panel

    episode, loss, peak_vel, grad_max, num_envs, num_steps, current_lr = data
    episode = int(episode)
    num_envs = int(num_envs)
    num_steps = int(num_steps)
    loss_f = float(loss)

    _loss_history.append(-loss_f)

    lr_f = float(current_lr)

    metric_parts = [
        f"[bold]Loss[/bold] {loss_f:.4f}",
        f"[bold]Peak Vel[/bold] {float(peak_vel):.2f} m/s",
        f"[bold]Grad[/bold] {float(grad_max):.2e}",
    ]
    if lr_f > 0:
        metric_parts.append(f"[bold]LR[/bold] {lr_f:.2e}")

    stats = _epoch_stats_tracker.get_and_reset()
    if stats is not None:
        avg_s, n = stats
        fps = num_envs * num_steps / avg_s
        metric_parts.append(f"[bold]FPS[/bold] {fps:.2e}")
        metric_parts.append(f"[bold]Fwd+Bwd[/bold] {avg_s * 1000:.1f} ms")

    chart_text = ""
    if len(_loss_history) > 1:
        chart_text = "\n" + "\n".join(_block_chart(_loss_history, _loss_history[-1], width=52, height=6))

    content = "  |  ".join(metric_parts) + chart_text
    _console.print(Panel(
        f"[green]{content}[/green]",
        title=f"Epoch {episode} - Return",
        title_align="left",
        border_style="yellow",
        padding=(0, 1),
    ))


def log_training_progress(
    episode: int,
    loss: jax.Array,
    peak_vel: jax.Array,
    grad_max: jax.Array,
    num_envs: int,
    num_steps: int,
    current_lr: jax.Array = None,
) -> None:
    """Conditionally log all training metrics every ``NUM_EPOCHS_PER_CALLBACK`` epochs."""
    if not ENABLE_PROGRESS_LOGGING:
        return
    if current_lr is None:
        current_lr = jnp.array(0.0)
    jax.lax.cond(
        episode % NUM_EPOCHS_PER_CALLBACK == 0,
        lambda x: jax.debug.callback(_print_training_progress, x),
        lambda x: None,
        operand=(
            episode, loss,
            peak_vel, grad_max,
            jnp.array(num_envs), jnp.array(num_steps),
            current_lr,
        ),
    )


# ---------------------------------------------------------------------------
# Runner state
# ---------------------------------------------------------------------------
class RunnerState(NamedTuple):
    """Immutable carrier for all mutable training state."""

    train_state: TrainState
    env_state: EnvState
    last_obs: jax.Array
    key: chex.PRNGKey
    epoch_idx: int
    time_scale: Optional[jax.Array] = None
    ref_poly_base: Optional[ReferencePolyTrajBase] = None


# ---------------------------------------------------------------------------
# Policy inference latency benchmark
# ---------------------------------------------------------------------------
_BENCH_WARMUP: int = 10
_BENCH_ITERS: int = 100


def _benchmark_policy_inference(
    apply_fn,
    params,
    sample_obs: jax.Array,
    num_envs: int,
) -> None:
    """
    Measure single-call policy inference latency outside of jax.lax.scan.

    Runs ``_BENCH_WARMUP`` warm-up iterations (to ensure XLA compilation is
    done and caches are hot), then ``_BENCH_ITERS`` timed iterations.  Reports
    per-call latency in microseconds for both batched (all envs) and single-env
    inference.

    This function is a no-op when ``ENABLE_PROFILING`` is ``False`` (never
    called in that case).
    """
    # JIT-compile a standalone forward pass
    @jax.jit
    def _infer_batched(params, obs):
        return apply_fn(params, obs)

    @jax.jit
    def _infer_single(params, obs):
        return apply_fn(params, obs[None])[0]

    single_obs = sample_obs[0]  # [obs_dim]

    # ---- Batched (num_envs observations) ----
    for _ in range(_BENCH_WARMUP):
        action = _infer_batched(params, sample_obs)
        jax.block_until_ready(action)

    t0 = time.time()
    for _ in range(_BENCH_ITERS):
        action = _infer_batched(params, sample_obs)
        jax.block_until_ready(action)
    elapsed_batched_us = (time.time() - t0) / _BENCH_ITERS * 1e6

    # ---- Single-env ----
    for _ in range(_BENCH_WARMUP):
        action = _infer_single(params, single_obs)
        jax.block_until_ready(action)

    t0 = time.time()
    for _ in range(_BENCH_ITERS):
        action = _infer_single(params, single_obs)
        jax.block_until_ready(action)
    elapsed_single_us = (time.time() - t0) / _BENCH_ITERS * 1e6

    print(
        f"[TIMER] policy_inference (batched, {num_envs} envs): "
        f"{elapsed_batched_us:.1f} µs/call  |  "
        f"single-env: {elapsed_single_us:.1f} µs/call  "
        f"({_BENCH_ITERS} iters, {_BENCH_WARMUP} warmup)"
    )


# ---------------------------------------------------------------------------
# Main training function (JIT-compiled)
# ---------------------------------------------------------------------------
@partial(
    jax.jit,
    static_argnames=(
        "env",
        "num_epochs",
        "num_steps_per_epoch",
        "num_envs",
    ),
)
def _train_bptt_jitted(
    env: Env,
    num_epochs: int,
    num_steps_per_epoch: int,
    num_envs: int,
    res_model_params: FrozenDict,
    runner_state: RunnerState,
    ref_poly_base: ReferencePolyTrajBase,
    fixed_ref_traj: jax.Array = None,
    init_time_scale=None,
):
    """Inner JIT-compiled short-horizon BPTT training loop (RASH-BPTT, paper
    Sec. 4.3).

    Each scan step rolls the residual-augmented hybrid ODE (paper Eq. 1-2)
    forward num_steps_per_epoch steps under the current policy, accumulates
    -E[reward] as the loss, and backprops through the integrator. The
    ``init_time_scale`` is held constant for the whole call: the ATS update
    in beta=1/alpha (paper Eq. 8-11) runs outside via
    ``lafr.algos.vjp.make_ats_step``. When the caller seeds the BPTT
    initial state from the just-collected real rollout
    (`_sample_anchored_train_state`), this loop closes the "RA" of RASH-BPTT.
    """
    if init_time_scale is None:
        init_time_scale = env.init_time_scale

    _prof_tick("obs_sync")

    raw_env = getattr(env, "unwrapped", env)
    if ref_poly_base is None:
        ref_poly_base = getattr(raw_env, "ref_poly", None)
    get_obs_vmapped = jax.vmap(raw_env._get_obs, in_axes=(0, 0, None))

    current_inner_state = runner_state.env_state.env_state

    if fixed_ref_traj is not None:
        ref_traj_init = jax.lax.stop_gradient(fixed_ref_traj)
    elif ref_poly_base is not None:
        ref_poly_init, _ = ref_poly_base.with_time_scale(init_time_scale).precompute(env.dt)
        ref_traj_init = jax.lax.stop_gradient(ref_poly_init.ref_traj)
    else:
        ref_traj_init = jax.lax.stop_gradient(raw_env.ref_traj)

    absolute_time = current_inner_state.time + current_inner_state.init_ref_traj_idx * env.dt
    synced_obs, _ = get_obs_vmapped(
        current_inner_state,
        absolute_time,
        (ref_traj_init, init_time_scale),
    )

    runner_state = runner_state._replace(
        ref_poly_base=None,
        time_scale=init_time_scale,
        last_obs=synced_obs,
    )

    _prof_tock("obs_sync")

    # Reference trajectory is constant for the call (no time-scale gradient).
    ref_traj_epoch = ref_traj_init

    # LR schedule function for logging (set by train.py)
    _lr_schedule_fn = getattr(raw_env, '_lr_schedule', lambda step: jnp.array(0.0))

    # ===================================================================
    # Epoch loop (scanned)
    # ===================================================================
    dr_force_max = float(getattr(raw_env, 'dr_force_max', 0.0))

    def epoch_fn(state: RunnerState, _):
        _prof_tick("epoch_total")
        if ENABLE_PROFILING:
            jax.debug.callback(_epoch_stats_tracker.start)

        apply_fn = state.train_state.apply_fn

        # Resample the per-env constant DR force at the start of each rollout.
        if dr_force_max > 0.0:
            key, dr_key = jax.random.split(state.key)
            dr_keys = jax.random.split(dr_key, num_envs)
            new_dr_force = jax.vmap(
                lambda k: jax.random.uniform(k, (3,), minval=-dr_force_max, maxval=dr_force_max)
            )(dr_keys)
            inner = state.env_state.env_state.replace(dr_force=new_dr_force)
            state = state._replace(
                env_state=state.env_state.replace(env_state=inner),
                key=key,
            )

        _prof_tick("epoch_fwd_bwd")
        @partial(jax.value_and_grad, has_aux=True)
        def loss_fn(policy_params, epoch_state: RunnerState):
            wrapped_env_state = epoch_state.env_state
            observations = epoch_state.last_obs
            rng = epoch_state.key

            # Truncated BPTT: stop_gradient on state every K steps to prevent
            # gradient explosion while allowing longer episodes.
            _tbptt_k = getattr(raw_env, '_tbptt_truncation_steps', 0)

            def step_fn(carry, step_idx):
                wrapped_state, obs_batch, rng_step = carry
                if _tbptt_k > 0:
                    do_trunc = (step_idx % _tbptt_k == 0) & (step_idx > 0)
                    wrapped_state = jax.tree.map(
                        lambda x: jnp.where(do_trunc, jax.lax.stop_gradient(x), x), wrapped_state
                    )
                    obs_batch = jnp.where(do_trunc, jax.lax.stop_gradient(obs_batch), obs_batch)

                _prof_infer_start()
                action = apply_fn(policy_params, obs_batch)
                action = jnp.clip(action, raw_env._action_low, raw_env._action_high)
                _prof_infer_stop()
                vel_now = wrapped_state.env_state.quadrotor_state.v

                rng_step, rng_envs = jax.random.split(rng_step)
                env_keys = jax.random.split(rng_envs, num_envs)

                next_wrapped_state, next_obs, reward, _, _, _ = env.step(
                    wrapped_state, action, res_model_params, env_keys, (ref_traj_epoch, init_time_scale),
                )
                return (next_wrapped_state, next_obs, rng_step), (reward, vel_now)

            (wrapped_env_state, observations, rng), (reward_traj, vel_traj) = jax.lax.scan(
                step_fn, (wrapped_env_state, observations, rng), jnp.arange(num_steps_per_epoch),
            )

            loss = -jnp.mean(reward_traj)
            next_epoch_state = epoch_state._replace(
                env_state=wrapped_env_state,
                last_obs=observations,
                key=rng,
            )
            return loss, (next_epoch_state, vel_traj)

        (loss, (runner_after_rollout, vel_traj)), grad = loss_fn(state.train_state.params, state)
        _prof_tock("epoch_fwd_bwd")

        _prof_tick("epoch_grad_apply")
        grad = jax.tree.map(lambda g: jnp.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0), grad)
        updated_train_state = state.train_state.apply_gradients(grads=grad)
        _prof_tock("epoch_grad_apply")

        next_state = runner_after_rollout._replace(
            train_state=updated_train_state,
            epoch_idx=state.epoch_idx + 1,
            time_scale=init_time_scale,
            ref_poly_base=None,
        )

        peak_vel = jnp.max(jnp.linalg.norm(vel_traj, axis=-1))
        grad_max = tree_abs_max(grad)
        current_lr = _lr_schedule_fn(updated_train_state.step)
        if ENABLE_PROFILING:
            jax.debug.callback(_epoch_stats_tracker.stop, loss)
        log_training_progress(
            state.epoch_idx, loss,
            peak_vel, grad_max, num_envs, num_steps_per_epoch,
            current_lr,
        )

        _prof_tock("epoch_total")

        return next_state, (loss, peak_vel, grad_max)

    _prof_tick("training_loop")
    runner_state_final, (losses, peak_vels, grad_maxes) = (
        jax.lax.scan(epoch_fn, runner_state, None, num_epochs)
    )
    _prof_tock("training_loop")

    time_scales = jnp.full((num_epochs,), init_time_scale, dtype=jnp.float32)

    return {
        "runner_state": runner_state_final,
        "metrics": losses,
        "time_scales": time_scales,
        "peak_vels": peak_vels,
        "final_time_scale": init_time_scale,
        "grad_maxes": grad_maxes,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def train_bptt(
    env: Env,
    env_state: EnvState,
    obs: jax.Array,
    train_state: TrainState,
    num_epochs: int,
    num_steps_per_epoch: int,
    num_envs: int,
    res_model_params: FrozenDict,
    key: chex.PRNGKey,
    ref_poly_base: ReferencePolyTrajBase = None,
    fixed_ref_traj: jax.Array = None,
    init_time_scale=None,
    start_epoch: int = 0,
):
    """High-level training entry point.

    Wraps arguments into a ``RunnerState`` and delegates to the JIT-compiled
    inner loop. ``init_time_scale`` is held constant inside the loop; ATS
    updates happen outside via the paper's VJP-sensitivity step.
    """
    runner_state = RunnerState(train_state, env_state, obs, key, epoch_idx=start_epoch)

    if ENABLE_PROFILING:
        t_call_start = time.time()

    result = _train_bptt_jitted(
        env,
        num_epochs,
        num_steps_per_epoch,
        num_envs,
        res_model_params,
        runner_state,
        ref_poly_base,
        fixed_ref_traj,
        init_time_scale=init_time_scale,
    )

    if ENABLE_PROFILING:
        jax.block_until_ready(result["metrics"])
        t_total_ms = (time.time() - t_call_start) * 1000.0
        print(f"[TIMER] train_bptt total (incl. JIT if first call): {t_total_ms:.2f} ms")
        final_params = result["runner_state"].train_state.params
        final_apply_fn = result["runner_state"].train_state.apply_fn
        _benchmark_policy_inference(final_apply_fn, final_params, obs, num_envs)

    return result

