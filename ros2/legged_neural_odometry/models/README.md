# 1.2.0 部署模型

本目录与 ROS2 的源码、launch 和 config 一起构成 1.2.0 的完整部署工程。
`estimator.onnx` 是当前默认模型，`calibration.json` 是对应校准，`model.json` 与 `implementation.json` 保留训练来源。
Python `Odometry()`、ROS2 launch 和打包服务均使用本目录的模型；不再需要选择 `sim2real_v2`。

```bash
ros2 launch legged_neural_odometry legged_neural_odometry.launch.py
```

```python
from g1_odom.runtime import Odometry
odom = Odometry()
adapter = odom.sensor_adapter()
```

IMU 使用骨盆原有安装点 `[0.04525,0,-0.08339] m`，输入绝对 SDK 关节角。
模型包含三种子集成，窗口 25 帧、50 Hz 特征；训练采用 270 条轨迹的微调配方。

本次按用户要求将已对照的新模型统一为部署默认；这不改变已有评测结果：组合扰动下有改善，
普通直行、弧线、启停仍有回退，部分协方差覆盖未达门限，尚未经过真机验收。
历史对照与验收记录保留在仓库 `reports/sim2real_v2/`，旧模型保留在 `releases/` 供复现。
未来训练先导出到 `outputs/training/models/`，经评估后再更新本部署目录。
