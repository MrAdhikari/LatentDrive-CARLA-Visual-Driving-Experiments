# LatentDrive: CARLA Visual Driving Experiments

**Author:** Manish Adhikari

An experimental project for autonomous-driving research in the CARLA simulator. It collects front-facing camera observations and vehicle controls from CARLA, represents images as compact latent vectors with a variational autoencoder (VAE), and searches for a driving policy with Covariance Matrix Adaptation Evolution Strategy (CMA-ES).

The repository contains a data-collection script, a CARLA environment, model definitions and pretrained model weights, an evolutionary policy-training script, and a small set of saved policy checkpoints and training plots. It is research code rather than a packaged application: CARLA, the Python API that matches the simulator, and the Python libraries used by the scripts must be installed separately.

## What the project does

The intended workflow has two stages:

1. **Collect driving data.** [`collect_data2.2.py`](collect_data2.2.py) connects to a CARLA server, spawns a Tesla Model 3 with a roof-mounted RGB camera, enables CARLA autopilot, and records camera frames alongside the vehicle controls returned by the simulator.
2. **Optimize a controller.** [`trained/cma2.py`](trained/cma2.py) loads the VAE and mixture-density recurrent network (MDN-RNN) weights, creates a `CarlaEnv`, and uses CMA-ES to optimize a compact neural-network controller from environment rewards.

The repository does **not** contain a script that trains the VAE or MDN-RNN from the collected rollouts. Their pretrained weights are included, but the code that produced those weights and a complete data-to-model training pipeline are not present.

**Important current blocker:** the included trainer is expected to fail on its first VAE encoding. Its image preprocessing produces 300 x 300 inputs, whose encoder output is 512 x 10 x 10 (51,200 flattened values), while the VAE's fully connected layers are configured for 41,472 values (512 x 9 x 9). The encoder output and configured layer size therefore do not match. This documentation records the issue; it does not change model code or checkpoint compatibility.

## How the pieces fit together

### Data collection

`collect_data2.2.py`:

- Connects to `localhost:2000` and uses the currently loaded CARLA world and its spawn points.
- Enables synchronous simulation and configures a fixed timestep of `1/3` second. Although a nearby comment says 5 FPS, this timestep corresponds to 3 simulation steps per second.
- Spawns a `vehicle.tesla.model3` and a 1920 x 1080 RGB camera positioned above it and pointed down.
- Enables vehicle autopilot through CARLA's Traffic Manager.
- Resizes each captured image to 300 x 300, converts it to grayscale, normalizes each frame using that frame's own minimum and maximum pixel values, and JPEG-encodes it at quality 20.
- Records the image bytes and the vehicle's throttle, steering, brake, hand-brake, and reverse values for each camera callback.
- Runs up to 250 rollouts of 500 simulation ticks each. Each rollout is saved as `carla_data_all/rollout_<number>.npz`; the numbering currently starts at `rollout_50.npz`. A `rollouts_metadata.npz` file is written at the end.

The data collection script is separate from the policy-training script: the checked-in training script does not read the generated rollout files.

### CARLA environment

[`trained/env2.py`](trained/env2.py) defines `CarlaEnv`, a small CARLA environment used by the training script. It loads a requested town (the trainer requests `Town10HD`), configures synchronous simulation at a 0.05-second fixed timestep, and creates a Tesla Model 3 with camera, collision, and lane-invasion sensors.

At reset, the environment chooses a random vehicle spawn point and returns an initial observation plus an empty info dictionary. Each step applies a `[steer, throttle, brake]` action, advances the world, and returns an observation, reward, termination flag, truncation flag, and info dictionary. The reward encourages speed and staying near the center of a driving lane, and penalizes lane invasions, collisions, and remaining stuck. Episodes also end after a wall-clock timeout.

The file includes top-level NPC-spawning and NPC-cleanup helper functions. They accept an environment-like `self` argument, but they are not methods of `CarlaEnv` and the training code does not call them.

### Models and policy optimization

[`trained/cma2.py`](trained/cma2.py) defines the model and optimization components:

- **VAE:** is intended to encode a 300 x 300 grayscale image into a 64-dimensional latent distribution. As currently configured, its encoder output size does not match the input size of its latent projection layers; see the blocker above.
- **MDN-RNN:** an LSTM-based network that predicts a mixture of Gaussian distributions over future latent states.
- **Controller policy:** a small two-layer neural network that maps the 64-dimensional latent vector to steering, throttle, and brake. Its output ranges are `[-1, 1]` for steering and `[0, 1]` for throttle and brake.
- **CMA-ES:** searches over the controller's parameters. Fitness is the negative average environment reward, because CMA-ES minimizes its objective.

The trainer configures 100 generations with a population of 16 candidates and evaluates each candidate over 3 episodes. Candidate evaluations run sequentially in the current code. Episodes can last up to 120 seconds, so a complete run can be very long. It saves the best policy and periodic policy/reward artifacts under `trained/policy/` when launched from the `trained` directory.

Although the MDN-RNN is loaded and called during policy evaluation, its predicted mixture output is not used to select the controller's action or otherwise affect the next observation. In the current training loop, the controller's action is based on the VAE latent encoding of the current camera image.

## Repository contents

| Path | Purpose |
| --- | --- |
| [`collect_data2.2.py`](collect_data2.2.py) | Collect CARLA camera/control rollouts while the vehicle is on autopilot. |
| [`loadtown.py`](loadtown.py) | Prints whether PyTorch can access CUDA; despite its name, it does not load a CARLA town. |
| [`trained/env2.py`](trained/env2.py) | CARLA environment, image preprocessing, and standalone NPC helper functions. |
| [`trained/cma2.py`](trained/cma2.py) | VAE/MDN-RNN/controller definitions and the CMA-ES training/evaluation loop. |
| [`trained/cmalado.py`](trained/cmalado.py) | Another, older-looking trainer variant. It imports `env.CarlaEnv`, but there is no `env.py` in the current repository. |
| [`trained/vae.pth`](trained/vae.pth) | Checked-in VAE checkpoint. |
| [`trained/mdn.pth`](trained/mdn.pth) | Checked-in MDN-RNN checkpoint. |
| [`trained/policy/`](trained/policy) | Saved policy checkpoints and reward plots/data for generations 5 and 10. |

The repository also tracks Python bytecode cache files under `trained/__pycache__/`. These are generated files, not source modules.

## Requirements

There is no `requirements.txt`, `pyproject.toml`, or other dependency manifest in the repository. Based on the imports in the scripts, the project needs:

- A CARLA server and the CARLA Python API compatible with that server release.
- Python packages: PyTorch, NumPy, OpenCV (`cv2`), Pillow, `cma`, and Matplotlib.
- A PyTorch build compatible with the machine's operating system and, if used, CUDA installation.

The exact versions used to create the checked-in checkpoints are not documented. Use the CARLA Python API distributed for the CARLA server version you install, and select compatible versions of the remaining packages in your own environment.

## Setup and running

### 1. Start CARLA

Install and start CARLA separately, then make its Python API available to the Python environment used below. The scripts connect to `localhost:2000`; ensure the simulator accepts a client connection on that host and port. The policy trainer requests `Town10HD`, so the CARLA installation must provide that map.

CARLA's synchronous-mode and world settings are modified by these scripts. Avoid running multiple clients that independently control the same world, and stop scripts cleanly so they can restore simulator settings and destroy their actors.

### 2. Install Python dependencies

Create and activate a Python environment compatible with your CARLA release. Install the CARLA-provided Python API and the required third-party packages listed above, using versions compatible with your simulator and PyTorch installation. This repository does not pin or install those dependencies for you.

### 3. Collect data (optional)

From the repository root, run:

```bash
python collect_data2.2.py
```

The script creates `carla_data_all/` in the current working directory. It attempts 250 rollouts, each with 500 ticks, and writes rollout archives as it goes. Collection can take a long time. Check the console output and the created archives to confirm that frames were recorded; the script can continue after a rollout error.

### 4. Train or evaluate the controller

The included trainer expects `vae.pth` and `mdn.pth` in its **current working directory** and imports `env2` from beside the script. Run it from `trained/` so those relative paths resolve to the checked-in files:

```bash
cd trained
python cma2.py
```

This attempts to start the CMA-ES optimization loop; it is not a short smoke test. With the current VAE dimensions, evaluation is expected to fail at the first image encoding before optimization proceeds. After that blocker is addressed, a full run can take a long time. The script runs its `main()` call at module load time, so importing it also starts training. It creates or writes policy files under `trained/policy/` (relative to the repository root when invoked as shown).

`trained/cmalado.py` is not a drop-in alternative in the current checkout: it imports a missing `env.py`, and its checkpoint paths also depend on the working directory.

### 5. Check CUDA availability

From the repository root:

```bash
python loadtown.py
```

This prints the boolean result of `torch.cuda.is_available()`. It does not test the CARLA connection or the model checkpoints.

## Outputs and checked-in training artifacts

- **Rollout archives:** `carla_data_all/rollout_*.npz` contain `observations` and `actions` values written by the data collector. Their precise downstream loading/training schema is not defined elsewhere in this repository.
- **Rollout metadata:** `carla_data_all/rollouts_metadata.npz` is written after the collection loop and records summaries for rollouts that completed and were saved.
- **Model checkpoints:** `trained/vae.pth` and `trained/mdn.pth` are loaded as PyTorch state dictionaries by `cma2.py`.
- **Policy checkpoints and reward curves:** `trained/policy/` currently contains `best_policy.pth`, generation 5 and generation 10 policy files, and reward plots/arrays for those generations. These files show saved intermediate artifacts; the repository does not include a final policy checkpoint or a written evaluation report.

The training script may overwrite policy files when run. Back up any results you want to keep before starting another run.

## Current limitations and refactoring candidates

These are observations from the current source, not changes made as part of this documentation update:

1. **Fix and validate VAE spatial dimensions.** The 300 x 300 preprocessed input produces a 512 x 10 x 10 encoder feature map, but the latent projections expect 41,472 values and the decoder reshapes to 512 x 9 x 9. Aligning the model dimensions also requires checking compatibility with the checked-in VAE checkpoint.
2. **Consolidate duplicated trainer/model code.** `cma2.py` and `cmalado.py` repeat model and controller definitions, but differ in environment imports, paths, and preprocessing. A shared implementation would reduce drift, after deciding which variant is authoritative.
3. **Make trainer startup explicit and paths robust.** `cma2.py` and `cmalado.py` call `main()` unconditionally. `cma2.py` also depends on the working directory for checkpoint and output paths. A main guard and paths derived from the script location would make imports safer and invocation less fragile.
4. **Resolve the stale trainer/environment mismatch.** `cmalado.py` imports `env.CarlaEnv`, but only `env2.py` exists in this checkout. Decide whether to remove/replace that trainer or restore the intended environment module before treating it as runnable.
5. **Clarify the world-model role.** The MDN-RNN is loaded and stepped, but its predictions are unused by the controller. Decide whether this is intentional or whether the policy should use recurrent state/predictions.
6. **Harden environment observations and resource cleanup.** `CarlaEnv._get_obs()` returns a 300 x 300 grayscale camera image after capture but a 480 x 640 x 3 placeholder before one is available. The collector's emergency cleanup destroys every vehicle and sensor in the CARLA world, rather than only actors it created. Consistent observations and ownership-scoped cleanup would make the scripts safer to run and easier to test.
7. **Make rollout timing and data alignment explicit.** The collector's comment says 5 FPS while its configured timestep is 1/3 second. It also appends images and controls in a sensor callback and logs callback timeouts; documenting or validating frame/action pairing and the saved NumPy dtypes would make generated data more reliable for future training.
8. **Add reproducible environment documentation.** There is no dependency manifest, CARLA/Python version record, VAE/MDN training code, or checkpoint provenance. Recording these would make it easier to reproduce results and determine which model assets match which code.

No application code has been refactored. These items are suggestions for a follow-up decision.
