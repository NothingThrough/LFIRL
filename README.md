# LFIRL

[Loop-Free Inverse Reinforcement Learning via Sequential Value Recovery with Q-Score Matching](https://arxiv.org/abs/2609.38955) · [PDF](https://arxiv.org/pdf/2609.38955)

LFIRL learns a reward function from expert demonstrations. It uses a diffusion or flow-matching policy to estimate relative action values, calibrates the value functions, and recovers the reward through Bellman consistency.

## Installation

Run all commands from the repository root. The Conda environment targets Linux with Python 3.9.21 and PyTorch built for CUDA 12.8.

```bash
conda env create -f environment.yml
conda activate LFIRL
```

## Training

Use `python train_lfirl.py --cfg environments/<config>.yml --seed 42` for every environment. The training flag `--seed` sets the random seed for **both policy training and reward recovery**, overriding `policy.seed` and `irl.seed` in the YAML file.

| Environment | Training command |
| --- | --- |
| [PointMaze UMaze](environments/PointMaze_UMaze-v3.yml) | `python train_lfirl.py --cfg environments/PointMaze_UMaze-v3.yml --seed 42` |
| [PointMaze Medium](environments/PointMaze_Medium-v3.yml) | `python train_lfirl.py --cfg environments/PointMaze_Medium-v3.yml --seed 42` |
| [PointMaze Large](environments/PointMaze_Large-v3.yml) | `python train_lfirl.py --cfg environments/PointMaze_Large-v3.yml --seed 42` |
| [Franka Kitchen](environments/FrankaKitchen-v1.yml) | `python train_lfirl.py --cfg environments/FrankaKitchen-v1.yml --seed 42` |
| [Adroit Hand Pen](environments/AdroitHandPen-v1.yml) | `python train_lfirl.py --cfg environments/AdroitHandPen-v1.yml --seed 42` |
| [Push-T](environments/PushT-v0.yml) | `python train_lfirl.py --cfg environments/PushT-v0.yml --seed 42` |

The YAML file sets the dataset, model architecture, training schedule, and output directories. The script loads a compatible pretrained policy or trains and saves one if none exists. It then learns the reward and evaluates it automatically.

To train both stages with a different seed, replace `42` with the desired value. Use a separate `paths.pretrained_dir` for each policy seed to avoid loading an incompatible checkpoint.

To reuse the pretrained policy and expert subset selected by `policy.seed`, replace `--seed 42` with `--irl-seed 1042`. This changes the seed for reward recovery and any uniform reference rollouts.

## Data and checkpoints

The [dataset loader](datasets/dataset.py) downloads missing demonstrations from Minari or the [Diffusion Policy archive](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip) and caches them as NumPy archives. All default paths are relative to the repository root.

| Directory | Contents |
| --- | --- |
| `expert_data/` | Expert demonstrations and any cached reference trajectories under `reference/` |
| `pretrained_policy/` | Policy checkpoints named `<env_tag>_<backend>_policy.pt` |
| `results/<env_tag>/<timestamp>/` | `q_net.pt`, `v_net.pt`, `b_net.pt`, `r_net.pt`, and `results.csv` |

The script prints the run directory and the path to `r_net.pt`. Each of the four network checkpoints includes its configuration and preprocessing statistics. The final row of `results.csv` records the evaluation result.

## Evaluation

The table shows the training data and evaluation method for each supplied configuration. The reference counts refer to uniform random rollouts used during training.

| Environment | Expert trajectories | Reference trajectories | Evaluation | Metric |
| --- | ---: | ---: | --- | --- |
| PointMaze (each layout) | 2,000 | 0 | Downstream SAC | Success rate |
| Franka Kitchen | 19 | 0 | Downstream SAC | Mean final-step reward |
| Adroit Hand Pen | 200 | 200 | Trajectory classification | Accuracy (%) |
| Push-T | 200 | 200 | Trajectory classification | Accuracy (%) |

**Downstream SAC** trains a policy with the learned reward for 250,000 steps and evaluates it in the original environment over 100 episodes.

**Trajectory classification** pairs each expert trajectory with a replay from the same initial state, adding Gaussian noise to the expert actions. The evaluator ranks all trajectories by cumulative learned reward and labels the top half as expert.

To repeat classification, use the `r_net.pt` path printed during training. Replace `RUN` with the timestamped run directory in this example.

```bash
python evaluate.py --reward_path results/gym_pusht_PushT-v0/RUN/r_net.pt --seed 52 --num_traj 200
```

In `evaluate.py`, `--seed` controls trajectory selection and action noise independently of the training seed. `--num_traj` counts pairs, so 200 selects 200 expert trajectories and 200 replays. Re-evaluation updates the accuracy row in the run's `results.csv`. For legacy checkpoints without observation statistics, the evaluator warns before scoring raw observations.

For Adroit Hand Pen, place the original [Minari](https://minari.farama.org/datasets/D4RL/pen/expert-v2/) `main_data.hdf5` in `expert_data/` before running training or evaluation. A matching `pen_eval52.npz` also works for the default 200 pairs at seed 52.

## Repository layout

- [`environments/`](environments/) contains the task configurations.
- [`datasets/`](datasets/) loads demonstrations and builds sequence windows.
- [`models/`](models/) defines the policy, value, and reward networks.
- [`policy_training/`](policy_training/) trains diffusion and flow-matching policies.
- [`utils/`](utils/) provides environment wrappers, preprocessing, logging, and downstream evaluation.
