# Changelog

## 1.2.1 — 2026-11-18

- Trajectory view plots heading-frame `vx` / `vy` at about 10 Hz, including while the robot is standing still.
- **Reset trail** clears the drawn path, the speed chart and the distance walked, then draws again from the current pose. `/g1/odom` keeps its pose.
- The page uses the node trail window (`trail_length_m` / `trail_duration_s`) and no longer asks for a distance or a time.

## 1.2.0 — 2026-11-18

- Robust standstill detection uses encoder displacement, quantiles/MAD, entry dwell and exit hysteresis;
  strong standstill suppresses network velocity bias regardless of its magnitude.
- Fixed 20 ms feature frames use time-weighted IMU data, interpolated joints/heading and process all frames across gaps.
- G1 SDK adapter validates absolute joint angles, motor mapping, sensor timing and IMU extrinsics/lever-arm correction.
- New data uses the native pelvis IMU with residual mounting, encoder, timing, vibration and dropout randomization.
- Continuous 2/4/8 s displacement supervision and model selection, with resumable training.
- Consolidate the 270-trajectory ensemble, calibration and metadata into `ros2/legged_neural_odometry/models/`.
  At user request, the new model is the unified ROS2/Python default after comparison. Historical acceptance failures
  and nominal-motion regressions remain documented; the old weights are retained only for historical comparison.
- Rust ROS 2 now matches the Python v2 runtime: robust standstill/configurable thresholds, fixed frames, device tick
  unwrapping, quaternion/extrinsic/lever-arm adapter and model-contract validation. Diagnostics expose raw/gated velocity.
- Install a single default model owned by the ROS2 package and remove the model-variant switch. The packaged unit
  starts that model directly. Humble Docker builds and end-to-end topic tests validate both models.
- ROS 2 node: built-in trajectory view at `http://<robot-ip>:18088/` (top-down path of the current run with heading
  arrows, coloured by `quality`). Served from the node with std only and polled with short incremental requests;
  `trail_length_m` / `trail_duration_s` set how much trail is kept, `web_enable` / `web_bind` / `web_port` the server.
  The info panel and the language button sit at the top right. Scroll zooms and drag pans the map; double-click resumes
  following the path. The current pose is one outline: a circle with a triangular heading nose.
- Debian file name includes the ROS distro: `legged-neural-odometry_<version>_humble_<arch>.deb`.
- systemd unit sets `HOME` and `ROS_LOG_DIR` (Humble exits without `HOME`) and sources the packaged
  `g1_dds.sh` (`ROS_DOMAIN_ID=0`, CycloneDDS on `enP8p1s0`) instead of `/home/unitree/unitree_ros2/setup.sh`.

## 1.0.0

- ROS 2 Humble node `legged_neural_odometry` (Rust, `r2r` + `ort`): subscribes to `/lowstate`, publishes `/g1/odom`
  with pose covariance and a `reset` service. Bundled message definitions live in `ros2/unitree_hg`.
- Debian packaging: `scripts/build-deb.sh` builds `dist/legged-neural-odometry_<version>_humble_<arch>.deb`
  (installs to `/opt/legged-neural-odometry`, enables a systemd service).
- GitHub Actions: the only workflow builds the `amd64` and `arm64` debs when a GitHub Release is published and
  attaches them (plus checksums and the ONNX model) to that release. The pytest CI workflow was removed.
- Environment: dependencies are declared only in `pyproject.toml`; `scripts/setup.sh [--cuda]` replaces
  `bootstrap.sh`, `bootstrap-cpu.sh`, `requirements-cpu.txt` and `requirements-lock.txt`.
- Documentation is bilingual: English by default, Chinese in `README.zh-CN.md` and `docs/zh-CN/`.
- Live web picture no longer stutters under CPU rendering: shadows and MSAA are off by default (`render_shadows`),
  frames are paced by wall clock at up to 15 fps and a frame is only rendered once the simulation has caught up with
  real time, so a slow renderer lowers the frame rate instead of slowing the robot down. Telemetry sends the last 15 s of samples plus a thinned full-run trajectory (`track`) instead of 10000 rows.

## 0.1.0

- Fix the simulation policy adapter: with a zero velocity command (norm < 0.1) the gait phase is zeroed and the robot
  stands still, matching the Unitree deployment code. Previously the robot stepped in place and drifted.
  Data, models, calibration and reports were all regenerated.
- The "Odometry" page now uses an MJPEG video stream background (1280x720, 30 fps) with floating panels and a 1 m
  world grid on the ground so that motion is visible.
- License: Apache License 2.0.
- First cleanup: `src/` layout, `pyproject.toml`, the `g1-odom` command, `docs/`.
- Planar odometry release: 3-seed TCN ensemble with aleatoric / epistemic uncertainty, pose covariance and `quality` alarms.
