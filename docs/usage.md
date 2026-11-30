**English** | [简体中文](zh-CN/usage.md)

# Usage

## 1.2.0 Python runtime and SDK input

The default `Odometry()` loads the 1.2.0 model from the ROS2 package and uses its native-IMU metadata:

```python
from g1_odom.runtime import Odometry

odom = Odometry()  # 1.2.0: ROS2 package model
adapter = odom.sensor_adapter()  # target IMU position comes from model metadata
sample = adapter.from_low_state(low_state, t_device)
result = odom.update(sample)
```

`t_device` is monotonic device sampling time in seconds. Use raw SDK `motor_state.q/dq` and `imu_state`, not callback
arrival time or joint angles with the walking-policy default pose subtracted. The motor indices are
`[0,1,2,3,6,7,8,9]`; angles and speeds are absolute rad and rad/s. `angle_convention='relative'` is rejected, although
the numbers alone cannot reliably identify an already-subtracted pose. SDK quaternions are wxyz and are transformed
to the pelvis frame before extracting yaw.

The assumed physical pelvis IMU location is `[0.04525,0,-0.08339]` m; verify it on the robot. Known extrinsics and
calibration can be supplied as `rotation_pelvis_sensor`, `imu_position`, `joint_zero` and `joint_scale`.
The adapter corrects angular/centripetal lever-arm acceleration to the model's target location: the pelvis origin for
v1, the native pelvis IMU for the 1.2.0 model. Angular acceleration needs a previous sample and differentiating noisy
gyro readings can degrade this correction. A torso IMU is rejected because its transform requires waist kinematics.

For asynchronous sensors, pass `imu_t` and `joint_t`. The maximum relative skew is 4 ms by default; buffer and align
independent streams on their device timestamps first. Rewriting timestamps does not synchronize measurements.
Already aligned `SensorSample` inputs in the correct frame and at the model's target IMU location remain supported.

Frames use a fixed 20 ms device-time grid: IMU is time-weighted, joints/gravity/yaw are interpolated, and every complete
frame across a packet gap is processed. The returned `result['t']` is the latest frame time, possibly earlier than the
last packet. Keep high-rate input; interpolation cannot recover lost high-frequency information.

For drift diagnosis, record `raw_velocity`, `stationary_degree`, `stationary_diagnostics` and gated `velocity`.
Diagnostics include joint-angle span, joint-speed P90, gyro P90, acceleration MAD spread and decision reason.
`Odometry(stationary_config={...})` accepts `dq_max`, `gyro_max`, `accel_std_max`, `q_span_max`, `q_step_max` and
`dwell_s`. Defaults passed simulation regression, not hardware calibration. Entry requires a full quiet window and
dwell; clear motion releases the constraint. Sustained standstill suppresses velocity regardless of network output.
Constant-speed carrying or sliding without joint motion can remain unobservable with these sensors alone.

The new model is the deployment default after comparison at user request. Recorded nominal regressions and
covariance-coverage failures remain documented; the default selection does not certify hardware accuracy. See the
[1.2.0 deployment report](../reports/1.2.0/deployment.md).

The Rust ROS 2 node now implements the same v2 preprocessing, standstill and sensor-adapter behavior. Rebuild and
install the updated node; replacing only the model leaves the old deployment logic in place.

## Inference API

```python
from g1_odom.runtime import Odometry
from g1_odom.sensors import SensorSample

odom = Odometry()            # default ros2/legged_neural_odometry/models/estimator.onnx; or pass a list of members + calibration='ros2/legged_neural_odometry/models/calibration.json'
# yaw is the hardware IMU yaw already transformed to the pelvis frame, in rad, e.g. low_state.imu_state.rpy[2]
# (check the mounting frame).
result = odom.update(SensorSample(t, gyro, accel, q, dq, imu_yaw=yaw, imu_yaw_t=t))
# result: None (not ready / no new frame) or
# {t, velocity: [vx, vy], pose: [x, y, yaw], stationary, ready, latency_us,
#  velocity_cov,   # [vx, vy] 2x2, row-major
#  pose_cov,       # [x, y, yaw] 3x3, row-major, matches the returned pose, maps directly to a ROS covariance
#  uncertainty,    # {'aleatoric_std', 'epistemic_std', 'epistemic_speed_std'}
#  quality}        # 'ok' | 'warn' | 'alarm': 1 s smoothed seed disagreement vs validation P99 / P99.9
```

## Input conventions

- Timestamps are monotonically increasing seconds. IMU units are rad/s and m/s²; the specific force while standing
  upright is about `[0, 0, +9.81]`. Sensor axes: x forward, y left, z up.
- `q` / `dq` are the eight hip and knee joints in rad and rad/s; the order is `g1_odom.common.JOINTS` (left then right
  leg: hip_pitch, hip_roll, hip_yaw, knee).
- Sensors run at 500 Hz, network features at 50 Hz. Normalization is part of the ONNX graph; feature names, rates,
  window, label frame and calibration parameters are stored in the model metadata.
- The v1 model expects IMU data at the pelvis origin; the 1.2.0 model uses the native pelvis IMU location stored
  in its metadata. Both use pelvis-aligned axes. Apply the appropriate extrinsic and lever-arm transforms.
- Velocity is in the gravity-aligned pelvis heading frame. Pose is relative to the moment the estimator became ready;
  yaw is zero at that moment and wraps continuously across ±π.
- A missing or invalid `imu_yaw` raises an error; there is no gyro-integration fallback. `imu_yaw_t` must not be later
  than the sample and not more than 20 ms older (a rejection limit, not a recommended latency).
- The network's gravity feature is built from the raw gyro and accelerometer and needs at least 0.75 s of continuous
  standing still for calibration; the simulation provides 1 s on a fixed stand at the start.

## Uncertainty and limits

- `yaw_drift_deg_min` defaults to 1°/min; replace it with the value measured for your IMU.
- The covariance is only calibrated on the training distribution. When `quality` is warn/alarm, the fusion side should
  down-weight the odometry or use it only as an alert.
- Stop or reset the odometry after a fall.

## Release files

In `ros2/legged_neural_odometry/models/` (`releases/` retains the historical v1 model):

- `estimator.onnx`: the three-seed ensemble. Input `features` (1 × 25 × 25), outputs `velocity`, `aleatoric_var`,
  `epistemic_var`; the `calibration` metadata carries the calibration parameters.
- `members/estimator_seed{0,1,2}.onnx`: single seeds with outputs `velocity`, `log_var`.
- `calibration.json`, `model.json` (validation evidence for window and mean source; label / trainer / training data
  hashes), `runtime.json` (output field conventions).
- `implementation.json`: hash snapshot of the implementation files at release time. The snapshot records training-time source; later deployment integration does not rewrite training provenance.

## Web console

```bash
scripts/run_web.sh               # http://127.0.0.1:18078, optionally --host 0.0.0.0 --port 18078
```

- **Odometry** shows the live MuJoCo stream alongside the estimated and reference trajectories. Adjust `vx`, `vy` and
  `wz` under the video. The dashboard shows horizontal error, position 1σ, quality and simulation time, with plots
  for the last 15 seconds of estimated velocity, horizontal error and position 2σ. Use the focus button or press
  `H` to expand the video.
- **Training and reports** shows data collection, the pipeline stage and deployment model status. It can start,
  resume or stop the pipeline and displays accuracy, uncertainty coverage and any online regression results tied
  to the deployed model's hash.

![Live MuJoCo dashboard recording with velocity controls](images/web_odometry.gif)

![Training and evaluation dashboard recording](images/web_training.gif)

Flat-ground walking uses the official Unitree G1 velocity policy (`assets/unitree_g1/policy.onnx`, loaded in plain
MuJoCo, no mjlab). It only drives the simulation and is independent of the odometry network. The server listens on
localhost by default and has no authentication; use SSH port forwarding or a listen address for remote access.

## ROS 2 node

`ros2/legged_neural_odometry` is a ROS 2 Humble node. It subscribes to `/lowstate` (`unitree_hg/msg/LowState`, reliable,
keep-last 10), takes the G1 SDK joint indices `0, 1, 2, 3, 6, 7, 8, 9` (hip_pitch, hip_roll, hip_yaw, knee of the left
and right leg), transforms the gyro, accelerometer and quaternion of `imu_state` into the pelvis frame and applies
the model-specific IMU lever arm. Once features are ready it publishes
`/g1/odom` (`nav_msgs/Odometry`) at about 50 Hz. `frame_id` defaults to `odom` and `child_frame_id` to `pelvis`. The pose
is relative to the first ready moment. `twist.linear.x/y` is the heading-frame velocity and `angular.z` is the gyro z of
the frame that closes it. The reset service is `/legged_neural_odometry/reset`.

The node uses `LowState.tick` for device-time features (configurable `tick_period_s`, default 0.001); duplicate ticks
are dropped, wrap is unwrapped, and a discontinuity or gap above 100 ms resets calibration. ROS header time is anchored
to the first received packet, then follows device/frame time. This removes arrival jitter from integration but is not
an absolute clock-synchronization protocol. `timestamp_source:=arrival` is an explicit fallback that logs a warning.
A non-finite sample also resets the estimator. Nothing is published before the standstill calibration completes or while the window is not
full. The accelerometer should read about 9.81 m/s² at rest; if nothing is ever published, the acceleration norm in the
log tells you whether the driver sends accelerations in g.

The installed systemd unit does not source `/home/unitree/unitree_ros2/setup.sh`. The same three settings live in
`/opt/legged-neural-odometry/g1_dds.sh`: `ROS_DOMAIN_ID=0`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, and CycloneDDS bound
only to `enP8p1s0`. The unit also sets `HOME=/root` and `ROS_LOG_DIR=/var/log/legged-neural-odometry`. Humble exits
while creating the context if `HOME` is unset, because it cannot expand `~/.ros/log`.

### Trajectory view

Open `http://<robot-ip>:18088/` to view the trajectory dashboard served by the ROS 2 node. The top-down map shows
x to the right and y up, with grid labels in metres. Path segments are mint for `ok`, amber for `warn` and pink for
`alarm`. Small arrows mark heading about every 0.5 m, a larger marker shows the current pose and heading, and the
dot marks the start. The translucent label beside the current marker shows x and y in metres and yaw in degrees.
Drag to pan and use the wheel or +/− buttons to zoom. Double-click, select **Auto-fit**, or
press `Home` while the map is focused to restore automatic framing.

The readouts show x, y, yaw, heading-frame velocity, estimate quality and distance walked. The status badge
indicates calibration, live samples, a stalled stream or a disconnected browser. The velocity chart shows
`vx` in mint and `vy` in lavender, with the newest sample on the right. Velocity is stored about every 100 ms,
including at rest, and is kept for `trail_duration_s` up to 20,000 samples. The header switches between English
and Chinese and remembers the selected language.

![ROS 2 trajectory dashboard showing simulated odometry](images/ros2_trajectory.gif)

The recording feeds MuJoCo sensor data through the project's Python estimator and replays its output in the
ROS 2 dashboard. It is a UI demonstration, not a recording from a physical robot or a running ROS 2 node.
[Static screenshot](images/ros2_trajectory.png).

The page polls with short `GET /api/trail` requests (every 200 ms, one response per connection, no WebSocket). The
first request returns the whole window; later ones pass `since=<cursor>&epoch=<epoch>` and get only the points and
speed samples newer than the cursor, plus the current pose. `oldest_t` and `oldest_speed_t` tell the page which old
points and speed samples to drop. An estimator reset (the reset service, a gap over 100 ms, time going backwards)
clears the trail and increments `epoch`; the page then starts over. Only the current run is kept, there is no history
or replay. `curl 'http://<robot-ip>:18088/api/trail'` returns the same JSON (`points` are
`[x, y, yaw, t_ms, quality, path_m]`, quality 0/1/2 = ok/warn/alarm; `speeds` are `[t_ms, vx, vy]`).

How much trail is kept is configurable; both limits apply and the older one wins:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `trail_length_m` | `50.0` | Path length kept, in metres; `0` disables the distance limit |
| `trail_duration_s` | `120.0` | Time kept, measured back from the newest point; `0` disables the time limit |
| `web_enable` | `true` | Serve the page |
| `web_bind` | `0.0.0.0` | Listen address |
| `web_port` | `18088` | Listen port |

A point is stored only after the robot moved 2 cm or turned about 2°, and at most 20000 points are kept regardless of the
limits. The page uses that node window and does not ask for a distance or a time. **Reset trail** sends
`POST /api/reset`: the drawn path, the speed chart and the distance walked are cleared, `epoch` increments, and drawing
starts again at the current pose. That button does not call the estimator reset service, so `/g1/odom` keeps its pose.
`GET /api/trail?length_m=&duration_s=` can still narrow one response, but never past the node's limits; `length_m`
shortens only the path, while the speed chart follows `duration_s`. The server has no authentication, so use it on a
trusted network or bind it to `127.0.0.1` and use SSH port forwarding. If the port is taken the node logs it and keeps
publishing odometry without the page. Example: `ros2 run legged_neural_odometry legged_neural_odometry --ros-args -p web_bind:=127.0.0.1 -p trail_length_m:=20`.

The `unitree_hg` message definitions are in `ros2/unitree_hg` and contain only `LowState`, `IMUState` and `MotorState`
with fields identical to the Unitree `/lowstate`. Building, packaging and running do not depend on
`uqi-r11-robot-interface`. When Unitree changes the `LowState` fields, update this copy too, otherwise deserialization
is misaligned.

On a development machine you only need to source ROS 2 Humble:

```bash
colcon build --base-paths ros2 --packages-select unitree_hg legged_neural_odometry
source install/setup.bash
ros2 launch legged_neural_odometry legged_neural_odometry.launch.py
```

Packaging, installing and removing. Prebuilt `amd64` and `arm64` debs are attached to every GitHub Release by
`.github/workflows/release.yml`; to build locally:

```bash
bash scripts/build-deb.sh        # writes to dist/
sudo dpkg -i dist/legged-neural-odometry_1.2.1_humble_$(dpkg --print-architecture).deb
sudo dpkg -r legged-neural-odometry
```

The deb installs into `/opt/legged-neural-odometry`; the package and service are both named
`legged-neural-odometry`. The service starts after installation and keeps running while `/lowstate` has no data.
Removal stops the service and disables it at boot. The version comes from `pyproject.toml` (currently 1.2.1); the
build checks that it matches `Cargo.toml` and `package.xml`.


## ROS 2 1.2.1 deployment and parameters

Rebuild and install the self-contained ROS2 package. Its `models/estimator.onnx` is the single default:

```bash
ros2 launch legged_neural_odometry legged_neural_odometry.launch.py
ros2 topic echo /g1/odom/diagnostics
```

Normal launch and the packaged service load the updated model directly. Use `model_path:=/absolute/model.onnx`
for an explicit override, and `params_file:=/absolute/runtime.yaml` for sensor calibration and standstill thresholds.
The template is `ros2/legged_neural_odometry/config/runtime.yaml`; restart the node after editing it.
The node requires raw absolute joint angles and a valid wxyz IMU quaternion, transforms that orientation to the pelvis
frame and extracts yaw. It no longer reads `rpy[2]` directly. IMU target location comes from the selected model metadata.
The standstill parameters are `stationary_dq_max`, `stationary_gyro_max`, `stationary_accel_std_max`,
`stationary_q_span_max`, `stationary_q_step_max`, `stationary_dwell_s` and `stationary_tau`.

The default assumes 1 ms per tick; verify against the driver or a recording. A frozen/zero tick must be fixed at the
driver, or explicitly use the arrival-time fallback. `LowState` provides only one common tick: the node cannot verify
independent internal IMU/encoder sampling skew. Drivers must align those streams before constructing the message.

The packaged systemd service also loads the 1.2.0 model directly. The unit sources `/opt/ros/humble/setup.bash`,
`/opt/legged-neural-odometry/g1_dds.sh` and `/opt/legged-neural-odometry/setup.bash`, then starts the node with
`model_path` set to the packaged `estimator.onnx`. It sets `HOME=/root` and
`ROS_LOG_DIR=/var/log/legged-neural-odometry`. Restart with `sudo systemctl restart legged-neural-odometry`.
Avoid launching another publisher on the same topics while the service runs. The default model still has
documented nominal-motion and coverage limitations.
See the [1.2.0 validation report](../reports/1.2.0/deployment.md).
