#!/usr/bin/env bash
# Start the ROS 2 odometry node and its trajectory page.
# The page listens on 0.0.0.0:18088. Cursor forwards that port to the local
# machine (see .vscode/settings.json); open http://localhost:18088/ there.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "run_ros: missing /opt/ros/humble/setup.bash" >&2
  exit 1
fi
# ROS setup files read unset variables; nounset must be off while sourcing.
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u

install_base="build/ros2-install"
if [[ ! -f "${install_base}/setup.bash" ]]; then
  echo "run_ros: first run, building unitree_hg and legged_neural_odometry"
  colcon build --base-paths ros2 \
    --packages-select unitree_hg legged_neural_odometry \
    --build-base build/ros2 \
    --install-base "${install_base}"
fi
set +u
# shellcheck disable=SC1091
source "${install_base}/setup.bash"
set -u

ort=""
for candidate in \
  "${ORT_DYLIB_PATH:-}" \
  /opt/onnxruntime/onnxruntime-linux-aarch64-1.31.0/lib/libonnxruntime.so \
  /opt/onnxruntime/onnxruntime-linux-x64-1.31.0/lib/libonnxruntime.so \
  /opt/legged-neural-odometry/lib/libonnxruntime.so
do
  if [[ -n "${candidate}" && -f "${candidate}" ]]; then
    ort="${candidate}"
    break
  fi
done
if [[ -z "${ort}" ]]; then
  echo "run_ros: libonnxruntime.so not found; set ORT_DYLIB_PATH" >&2
  exit 1
fi
export ORT_DYLIB_PATH="${ort}"
ort_dir="$(dirname "${ort}")"
export LD_LIBRARY_PATH="${ort_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

echo "run_ros: trajectory page http://localhost:18088/ (forwarded to this machine's port 18088)"

exec ros2 launch legged_neural_odometry legged_neural_odometry.launch.py
