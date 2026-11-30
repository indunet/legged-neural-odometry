**English** | [简体中文](zh-CN/development.md)

# Development and reproduction

## Environment

```bash
bash scripts/setup.sh            # Python 3.12, uv, Linux; CPU-only PyTorch by default, no NVIDIA driver needed
sudo apt install libosmesa6      # MuJoCo offscreen rendering without a GPU
.venv/bin/python -m g1_odom fetch --verify
```

With an NVIDIA GPU and a matching driver use `bash scripts/setup.sh --cuda` to install the CUDA build of PyTorch.
Dependencies are declared only in `pyproject.toml`; the script installs this package in editable mode
(`pip install -e ".[dev]"`) and verifies `assets/unitree_g1/`. The project uses a `src/` layout and subprocesses are
started with `python -m g1_odom...`, so the editable install must be done first.
Optional dependency groups in `pyproject.toml`: `sim` (MuJoCo simulation), `train` (PyTorch/ONNX training) and `dev`
(tests and browser smoke test).

The G1 model and walking policy live in `assets/unitree_g1/`; their origin and checksums are recorded in
`configs/assets.lock.json`. `scripts/fetch_assets.py` only verifies; it does not clone external repositories. The
simulation loads these files with plain MuJoCo and does not install mjlab.

Local resource configuration: copy `configs/resources.example.json` to `configs/resources.json` (ignored by Git).
`device` defaults to `cpu` and `render_gl` to `osmesa`. With a GPU you can set `render_gl` to `egl` and set
`render_gpu`. `render_width`, `render_height` and `render_fps` (default 15, wall-clock) control the live web picture;
`render_shadows` (default `false`) turns on shadows and 4x MSAA, which costs about 250 ms per frame under `osmesa` and
should only be enabled with `egl`. An already set `MUJOCO_GL` environment variable takes precedence over the config file.

## Reproducing the full pipeline

v2 data, checkpoints, reports and candidate weights are separate from v1. Use a fresh artifact root when changing
training scale or recipe:

```bash
# Full recipe: 3110 new trajectories, 3 seeds, 40 x 600 steps, 2/4/8 s displacement supervision.
G1_ODOM_ARTIFACT_ROOT="$PWD/outputs/full_v2" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m g1_odom run --device cpu --skip-online

# Completed development recipe: 270 trajectories, fine-tuned means 16 x 100, batch 256; variance 4 x 80.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m g1_odom run --development --device cpu --skip-online

# Paired legacy/new-runtime/candidate regression, including standing, slow walking, stop/go and faults.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python scripts/verify_sim2real_v2.py --workers 4
```

`G1_ODOM_ARTIFACT_ROOT` moves generated artifacts only; source and robot assets remain in the repository. Without it,
v2 uses `data/g1_planar_v2/`, `runs/sim2real_v2/`, `reports/sim2real_v2/` and `outputs/training/models/`.
Training and calibration do not overwrite the deployed model in `ros2/legged_neural_odometry/models/`. Keep `--development` consistent when resuming.
The completed 270-trajectory run is not a completed 3110-trajectory retrain.

## Individual stages

```bash
# collect (existing matching trajectories are reused) -> data audit -> label audit -> train -> calibrate -> test;
# every stage can be interrupted and resumed
.venv/bin/python -m g1_odom run --device cpu
# run a single stage
.venv/bin/python -m g1_odom run --stage evaluate --skip-online
```

The stages are `collect`, `audit`, `labels`, `train`, `calibrate` and `evaluate`. Training only accepts the
corresponding v2 dataset. Checkpoints record label, trainer, sensor, trajectory-loss, data and recipe hashes and reject
incompatible reuse. Editing these sources, even formatting, can invalidate checkpoints. Use one CPU/GPU and at most
8 collection processes; lower this with `resources.json` or `--workers`. Full training cost depends on the hardware.

Candidate implementation hashes are a snapshot of training-time source. Pulling upstream does not change the
historical training provenance; validate the merged runtime separately. The Rust v2 port is validated with Python
golden traces and installed-node topic tests in ROS 2 Humble Docker; see the [integration report](../reports/sim2real_v2/ros2_integration.md).

## Tests

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest
PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/browsers" .venv/bin/python scripts/web_smoke.py
```

The browser smoke test needs Playwright and its Chromium:
`PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/browsers" .venv/bin/playwright install chromium`.
Screenshots are written to `docs/images/` and results to `reports/web_smoke.json`.
Some tests need `assets/unitree_g1/` (`fetch --verify`) or `data/g1_planar/`; tests without data are skipped.

To refresh the PNGs and GIFs for all three dashboards, install `.[sim]` and `playwright`, then run:

```bash
OPENBLAS_NUM_THREADS=1 PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/browsers" .venv/bin/python scripts/capture_docs.py
```

This uses the local MuJoCo renderer and the evaluation report for the active model. It does not start training or
require a running ROS 2 node. Set `MUJOCO_GL=egl` if your machine uses EGL for headless rendering.

## Release

Publishing a GitHub Release with tag `vX.Y.Z` triggers `.github/workflows/release.yml`. It builds Debian packages
for Humble and Jazzy on both amd64 and arm64, then attaches the four packages, their `.sha256` files,
`estimator.onnx` and `calibration.json` to that release. Manual runs only generate Actions artifacts.
For version checks and local packaging instructions, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## Git

Training data, dependencies, checkpoints and run files are ignored by Git; `assets/unitree_g1/`, released ONNX files,
source, configs and reports can be committed.
