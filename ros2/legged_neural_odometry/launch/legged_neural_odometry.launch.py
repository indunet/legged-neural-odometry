import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_node(context):
    share = get_package_share_directory("legged_neural_odometry")
    override = LaunchConfiguration("model_path").perform(context)
    model = override or os.path.join(share, "models", "estimator.onnx")
    params_file = LaunchConfiguration("params_file").perform(context)
    return [Node(
        package="legged_neural_odometry", executable="legged_neural_odometry",
        name="legged_neural_odometry", output="screen",
        parameters=[{
            "model_path": model,
            "timestamp_source": LaunchConfiguration("timestamp_source").perform(context),
            "tick_period_s": float(LaunchConfiguration("tick_period_s").perform(context)),
            "lowstate_topic": "/lowstate", "odom_topic": "/g1/odom",
            "odom_frame": "odom", "base_frame": "pelvis",
            "joint_index": [0, 1, 2, 3, 6, 7, 8, 9],
            "joint_sign": [1.0] * 8,
            "yaw_drift_deg_min": 1.0,
            "web_enable": True,
            "web_bind": "0.0.0.0",
            "web_port": 18088,
            "trail_length_m": 50.0,
            "trail_duration_s": 120.0,
        }, params_file],
    )]


def generate_launch_description():
    share = get_package_share_directory("legged_neural_odometry")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=os.path.join(share, "config", "runtime.yaml")),
        DeclareLaunchArgument("model_path", default_value="", description="Optional explicit ONNX path"),
        DeclareLaunchArgument("timestamp_source", default_value="device_tick"),
        DeclareLaunchArgument("tick_period_s", default_value="0.001",
                              description="Seconds per LowState.tick unit; verify on your driver"),
        OpaqueFunction(function=launch_node),
    ])
