#!/usr/bin/env bash
# Installed systemd entrypoint. Environment overrides are read from /etc/default/legged-neural-odometry.
set -eo pipefail
ODOM_PREFIX="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source /opt/ros/humble/setup.bash
if [[ -f "${ODOM_PREFIX}/g1_dds.sh" ]]; then
  source "${ODOM_PREFIX}/g1_dds.sh"
fi
source "${ODOM_PREFIX}/setup.bash"
ODOM_ARGS=(--ros-args --params-file "${G1_ODOM_PARAMS_FILE:-${ODOM_PREFIX}/share/legged_neural_odometry/config/runtime.yaml}"
  -p "model_path:=${G1_ODOM_MODEL_PATH:-${ODOM_PREFIX}/share/legged_neural_odometry/models/estimator.onnx}")
exec "${ODOM_PREFIX}/lib/legged_neural_odometry/legged_neural_odometry" "${ODOM_ARGS[@]}" "$@"
