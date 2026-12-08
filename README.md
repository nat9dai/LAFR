<div align="center">

# 𝗟𝗔𝗙𝗥: Learning Agile Quadrotor Flight in the Real World

[Yunfan Ren](https://renyunfan.github.io/) &nbsp;·&nbsp;
Zhiyuan Zhu &nbsp;·&nbsp;
[Jiaxu Xing](https://jiaxux.ing/) &nbsp;·&nbsp;
[Davide Scaramuzza](https://rpg.ifi.uzh.ch/people_scaramuzza.html)

*Robotics and Perception Group, University of Zürich*

**Robotics: Science and Systems (RSS) 2026**

[![Project Page](https://img.shields.io/badge/Project_Page-LAFR-blue?logo=githubpages)](https://rpg.ifi.uzh.ch/lafr)
[![arXiv](https://img.shields.io/badge/arXiv-2602.10111-b31b1b?logo=arxiv)](https://arxiv.org/abs/2602.10111)
[![YouTube](https://img.shields.io/badge/YouTube-Video-FF0000?logo=youtube)](https://youtu.be/yz7j-giwJZc)
[![License: GPLv3](https://img.shields.io/badge/license-GPLv3-blue)](https://opensource.org/license/gpl-3-0)

</div>

> A self-adaptive framework that learns agile quadrotor flight directly in the real world — without precise system identification, without offline Sim2Real transfer, and without conservative safety margins. The system evolves a base policy from a peak speed of **2.0 m/s** to **7.3 m/s** within roughly **100 seconds** of physical flight time.

<div align="center">

</div>

<p align="center">
  <a href="https://youtu.be/yz7j-giwJZc">
    <img src="assets/yt.jpg" alt="Motion-aware Event Suppression for Event Cameras" width="800"/>
  </a>
</p>

### 🌐 &nbsp; Project Page: [**rpg.ifi.uzh.ch/lafr**](https://rpg.ifi.uzh.ch/lafr)
## 📄 Citation

If you find our work and/or code useful, please cite our paper:

```bibtex
@inproceedings{ren2026agile,
  title  = {Learning Agile Quadrotor Flight in the Real World},
  author = {Ren, Yunfan and Zhu, Zhiyuan and Xing, Jiaxu and Scaramuzza, Davide},
  booktitle = {Robotics: Science and Systems (RSS)},
  year   = {2026}
}
```

## 📃 Abstract

We present LAFR, a self-adaptive learning framework that achieves agile quadrotor flight directly in the real world, eliminating the need for precise system identification, offline Sim2Real transfer, and conservative safety margins. The framework chains three load-bearing contributions: (1) a hybrid quadrotor ODE in which rigid-body dynamics and a learned residual share a single continuous-time integrator, integrated by a Lie-group RK4 scheme on SO(3) so ω-residuals propagate into translational state within a single step; (2) a consistent-IO residual MLP trained AD-through-integrator with spectral-norm regularization, whose loss runs the integrator inside the optimization and minimizes the geodesic distance to the measured next state; and (3) Adaptive Temporal Scaling (ATS) via closed-loop sensitivity in β = 1/α, with a smooth quadratic barrier and an SO(3) geodesic component in the tracking-error metric. Together these implement RASH-BPTT (Real-world Anchored Short-horizon Backpropagation Through Time) for in-flight policy updates. 

## 🛠 Installation

The code has been tested on:

```yaml
Ubuntu: 22.04 / 24.04 LTS
Python: 3.11 (conda env recommended)
CUDA: 12 / 13 (GPU), or CPU
GPU: RTX 4090 / 5090 (Blackwell)
```

## 📦 Setup

Clone the repo and set up the conda environment. We recommend [Mambaforge](https://github.com/conda-forge/miniforge#mambaforge) because it resolves the JAX/CUDA stack in seconds where stock `conda` can take minutes:

```bash
git clone https://github.com/uzh-rpg/LAFR.git
cd LAFR
mamba create -n lafr python=3.11 -y
mamba activate lafr
```

GPU host (CUDA 13 / Blackwell):

```bash
pip install --upgrade "jax[cuda13]"
```

GPU host (CUDA 12):

```bash
pip install --upgrade "jax[cuda12]"
```

CPU-only:

```bash
pip install --upgrade "jax[cpu]"
```

Then install LAFR:

```bash
pip install -e ".[dev]"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## 📖 Quick-Start

LAFR has a **single entry point** that chains base-policy training and online learning end-to-end:

```bash
$ python -m lafr.online_learning.run_pipeline --cfg lafr/cfg/online.yaml
```

Each invocation:

1. Trains a base tracking policy from `lafr/cfg/base.yaml` (~22 s on an RTX 5090, 2048 envs × 500 epochs by default) and saves it under `outputs/tracking/v*/policy_params`.
2. Runs the online residual-learning + ATS loop, writing versioned policies, datasets, ATS diagnostics, metrics, and a Rerun recording to `outputs/online_learning/v*/`.

Useful flags:

| Flag                                              | Effect                                                                       |
| :------------------------------------------------ | :--------------------------------------------------------------------------- |
| `--base-policy-dir <path>`                      | Reuse an existing checkpoint, skipping base-policy training                  |
| `--skip-base-training`                          | Require an existing base policy; do not retrain                              |
| `--base-cfg <path>` / `--base-log-dir <path>` | Override the base-training config or output dir                              |
| `--iterations N` / `--policy-epochs N`        | Override defaults from `online.yaml`                                       |
| `--smoke`                                       | Shrink both stages to a few epochs for a quick CPU sanity check (used by CI) |
| `--no-record-rerun`                             | Disable the bundled Rerun `.rrd` recording                                 |

### 📂 Visualization

The pipeline writes a [Rerun](https://rerun.io) recording to the run dir. Activate the conda env (so the bundled `rerun` viewer is on PATH) and open the recording on the host:

```bash
conda activate lafr
rerun outputs/online_learning/<run_dir>/online_learning.rrd
```

The bundled blueprint sets `sim_time` as the default timeline and pre-lays out a 3D spatial view plus five time-series panels:

| Path                          | Description                                                      |
| :---------------------------- | :--------------------------------------------------------------- |
| `world/drone_model`         | Per-step body-frame RGB triad (red/green/blue = body x/y/z)      |
| `world/drone_trail`         | Short rolling tail of the drone position                         |
| `world/reference`           | Figure-8 reference path                                          |
| `world/reference_target`    | Current reference target                                         |
| `world/wind`                | Subtle drifting arrow grid showing the applied wind acceleration |
| `world/policy_version`      | Rasterized "policy vN  alpha=…" label, world-space geometry     |
| `timeseries/speed`          | Speed [m/s] over the rollout                                     |
| `timeseries/omega`          | 3-axis body rate cmd + feedback, Y range pinned to ±7 rad/s     |
| `timeseries/thrust`         | Commanded total thrust                                           |
| `timeseries/tracking_error` | Position error norm                                              |
| `timeseries/time_scale`     | Reference time scale α                                          |

## 🚁 Charpi in PX4 SITL + Gazebo

Online LAFR on the Charpi drone, flown through PX4 SITL + Gazebo with the ROS 2 stack in
[realflight_ws](https://github.com/nat9dai/realflight_ws) (`lafr_node` in `rl_infer`, `lafr.launch.py` in
`offboard_state_machine`). The drone flies a 4 x 2 m figure-8 at 1.2 m along the 135° diagonal of a
4 x 4 m room; the learner trains the residual + policy between 5 s flight chunks and hot-swaps new versions.

One-time setup (learner env + ROS packages):

```bash
conda create -n lafr python=3.11 -y
~/miniconda3/envs/lafr/bin/pip install -e ~/drone/LAFR"[dev]" "jax[cuda12]==0.10.2"
cd ~/realflight_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select rl_infer offboard_state_machine
```

The base policy is tracked in `checkpoints/charpi_base/policy_params` and used by default. Retrain it
(~20 s on a GPU) after changing the path (`ref_*`) or `min_time_scale` in `lafr/cfg/base_charpi.yaml`:

```bash
~/miniconda3/envs/lafr/bin/python -c "import argparse; from lafr.scripts.train import train_base_policy; train_base_policy(argparse.Namespace(task='tracking', log_dir='outputs/tracking_charpi', cfg='lafr/cfg/base_charpi.yaml', seed=42, num_envs=None, num_epochs=None, lr=None, no_rerun=True))"
```

Run, one terminal each:

```bash
MicroXRCEAgent udp4 -p 8888
```

```bash
GATE_HEIGHT=-5 ~/realflight_ws/src/charpi_vision_description/sitl_charpi_gate.sh 0
```

```bash
source /opt/ros/humble/setup.bash && source ~/realflight_ws/install/setup.bash
ros2 launch offboard_state_machine lafr.launch.py iterations:=10
```

In the launch terminal: `bbb` record a bag, `ttt` take off to the room centre, `fff` start LAFR
(after the drone has settled), `lll` fly back to the centre and land, `q` instant position hold.
After an abort: `ttt`, wait, `fff`. Results go to `outputs/online_learning/<run>` (metrics,
per-version residuals, `residuals/final`) and the raw flight data to `outputs/sitl_exchange/<stamp>`.

### Acceleration + yaw level (branch `charpi_acc`)

The same loop one level up: the policy outputs a world acceleration (ENU, gravity excluded) and two
heading outputs that turn the nose relative to its current heading; `lafr_acc_node` flies them as a PX4
`TrajectorySetpoint` in offboard acceleration mode, and PX4 runs the inner loops. The learner's model is a
point mass (`lafr/objects/point_mass.py`, `lafr/envs/acc_tracking_env.py`): the acceleration and the heading
each follow their command with a first-order lag (6 / 6 / 17.5 1/s for x / y / z, 2.5 1/s for yaw, from
SITL step tests), and the residual adds an acceleration and a yaw rate (`lafr/modules/acc_residual_module.py`).
`env.yaw_target` picks the variant: `fixed` (nose along ENU +x), `centre` (nose toward the room centre;
the yaw cost fades out within 0.5 m of it) or `corner` (nose toward `env.yaw_corner`, ENU (2, 2): the room
corner off the figure-8's axis, never closer than 2.2 m, so the nose turns at most ~1.8 rad/s). Base
policies: `checkpoints/charpi_acc_{fixed,centre,corner}`. Retrain one (~25 s on a GPU):

```bash
~/miniconda3/envs/lafr/bin/python -m lafr.scripts.train --cfg lafr/cfg/base_charpi_acc.yaml --log_dir outputs/base_acc_fixed --yaw-target fixed --no-rerun
```

Run as above, with the tilt limit raised for these runs (fast laps need ~57 deg; PX4 keeps the value in its
parameter file, so pass `PX4_PARAM_MPC_TILTMAX_AIR=45` to go back to the default):

```bash
PX4_PARAM_MPC_TILTMAX_AIR=60 GATE_HEIGHT=-5 ~/realflight_ws/src/charpi_vision_description/sitl_charpi_gate.sh 0
```

```bash
source /opt/ros/humble/setup.bash && source ~/realflight_ws/install/setup.bash
ros2 launch offboard_state_machine lafr_acc.launch.py yaw:=fixed iterations:=10
```

Same keys (`fff` engages source `lafr_acc`); `yaw:=centre` or `yaw:=corner` flies another variant.

## ⚙️ Core Library

The core library is the `lafr/` package. For more on each sub-module see its own `README.md` (where present).

| Component            | Summary                                                                                                                                                           |
| :------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `algos/`           | BPTT trainer + ATS closed-loop sensitivity step (paper Eq. 8–11)                                                                                                 |
| `cfg/`             | `base.yaml` (base-policy training) + `online.yaml` (online pipeline)                                                                                          |
| `envs/`            | JAX state-based trajectory-tracking environment + wrappers                                                                                                        |
| `modules/`         | Policy MLP and residual MLP (paper Eq. 5)                                                                                                                         |
| `objects/`         | `quadrotor.py` (high-level), `quadrotor_dynamics.py` (Lie-group RK4 primitive), reference trajectories                                                        |
| `online_learning/` | The pipeline as a sub-package:`run_pipeline.py` (entry point) + `cli.py` / `tui.py` / `rerun_logging.py` / `io.py` / `env_setup.py` / `pipeline.py` |
| `scripts/`         | `train_base_policy` implementation, called by `run_pipeline`                                                                                                  |
| `tests/`           | Env-level pytest sanity + bit-exact consistency test                                                                                                              |

The repository also ships `tools/diff_run.py`, an Orbax-aware bit-exact diff used by the pytest consistency check.

## 🔬 Reproducibility & tests

```bash
# Quick CPU end-to-end smoke run (the CI bar):
$ JAX_PLATFORMS=cpu python -m lafr.online_learning.run_pipeline --smoke \
    --seed 42 --no-record-rerun \
    --output-dir outputs/_baseline_online \
    --base-log-dir outputs/_baseline_tracking

# Verify the pipeline output is bit-exact against a saved baseline:
$ LAFR_BASELINE_DIR=outputs JAX_PLATFORMS=cpu pytest -q lafr/tests
```

`tools/diff_run.py` compares two run directories Orbax-aware (it loads each checkpoint and compares the deserialized tensors, since Orbax's on-disk layout drifts across saves while the underlying floats are deterministic).

## 🙏 Acknowledgements

This work was developed at the [Robotics and Perception Group](https://rpg.ifi.uzh.ch/), University of Zürich. The Python-only differentiable simulator is built on JAX and Flax; the visualizer is [Rerun](https://rerun.io). We thank the authors of [flightning](https://github.com/uzh-rpg/rpg_flightning) for open-sourcing their differentiable quadrotor simulator, which provided the foundation of this codebase, and the authors of [learning_on_the_fly](https://github.com/uzh-rpg/learning_on_the_fly) for this README template. We also acknowledge the use of [Claude](https://claude.ai/) (Anthropic) and [Codex](https://openai.com/codex/) (OpenAI) as coding assistants during the refactoring and cleanup of this codebase.
