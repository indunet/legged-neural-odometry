# 1.2.0：统一 ROS2 部署

按用户要求，完成对照后将新运行时、模型与配置统一纳入 `ros2/legged_neural_odometry/`。
此前独立的 `releases/sim2real_v2/` 已移除，新权重及对应校准、元数据直接位于 ROS2 包的 `models/`。
ROS2 普通 launch、打包服务、Python 默认运行时、Web 仿真和发布流水线均使用同一份权重。

## 当前目录

```text
ros2/legged_neural_odometry/
├── src/          Rust 运行时与 ROS2 节点
├── models/       默认 ONNX、对应校准、训练来源与部署说明
├── config/       外参与静止门限
├── launch/       常规启动入口
├── scripts/      服务入口
└── tests/        仅依赖包内模型的 Python 黄金对照与 Rust 测试
```

不再安装两套部署模型，也不再提供 `model_variant` 选择。ROS2 构建不读取仓库外层 `releases/`。
原始 v1 权重仍位于 `releases/`，仅供历史对照；历史报告仍位于 `reports/sim2real_v2/`。
之后训练的待评估模型导出到 `outputs/training/models/`，避免训练任务自动覆盖已部署模型。

## 启动

```bash
ros2 launch legged_neural_odometry legged_neural_odometry.launch.py
ros2 topic echo /g1/odom/diagnostics
```

默认模型是包内 `models/estimator.onnx`，其 SHA256 保持：
`240c2a03bd2e05d358ecd115f99c6c82bb52568165b5eb149393dca7dd436a5a`。

安装本次重新生成的 `dist/legged-neural-odometry_1.2.0_amd64.deb` 后，服务默认也加载该模型，
无需设置 `G1_ODOM_MODEL_PATH`。保留 `model_path`、`params_file` 及服务环境变量作为自定义标定入口。
若已有显式指向旧 `models/sim2real_v2/` 的服务环境覆盖，应删除该覆盖或改成 `models/estimator.onnx`。

## 验证

- 43 项 Python 测试通过，默认模型与对应成员集成、协方差一致。
- Humble Docker 内完整构建、重新生成并安装 1.2.0 deb。
- 仅复制 `ros2/` 到独立目录，也能完成两个 ROS2 包的构建；包内测试不再依赖外部旧模型。
- 8 项 Rust 测试覆盖默认权重的规则输入、抖动/丢包/噪声/启停/yaw 跨界、外参与杆臂转换、设备 tick 与异常输入。
- 安装后的普通 launch 不带模型选择参数，262 帧与 Python 对齐：最大速度差 `8.94e-8 m/s`，最大 XY 差 `2.51e-8 m`。
- 约 `0.09494 m/s` 的静止原始偏置被门控到 `1.48e-6 m/s`；运动释放、reset、时间抖动和 uint32 tick 溢出通过。
- 默认服务入口不带模型环境覆盖，日志确认读取新权重、预处理版本 2 和原有骨盆 IMU 位置。
- 包内不再存在 `models/sim2real_v2/`。

详细结果：[话题测试](ros2_smoke.json)、[服务检查](service_check.json)、[构建与源码快照](build.json)。
测试环境为保留容器 `g1-odom-humble-check`，镜像 `ros:humble-ros-base`，amd64。

## 历史评测事实

本次按用户要求改变部署目录与默认模型选择，没有重新训练或改写模型，也不把历史验收失败改写成通过。
已有对照中，新模型在组合传感器故障下改善，但标称直行、弧线和启停有回退，部分协方差覆盖不足。
原始数据与 `promotion_recommended=false` 记录保留在
[acceptance.json](../sim2real_v2/acceptance.json) 和 [implementation.md](../sim2real_v2/implementation.md)。

该记录与当前“用户指定为默认部署模型”的决定分别记录在 `models/deployment.json` 中。
没有进行真机或 ARM64 执行验证。
