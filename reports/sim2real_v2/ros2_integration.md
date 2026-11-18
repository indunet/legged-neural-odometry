# 1.2.0：ROS2 v2 部署同步与 Humble Docker 验证

> 历史记录：下文保留整合前的候选/默认区分及实测结果。随后按用户要求，新模型已并入 ROS2 1.2.0 默认部署；当前路径和验证见 [1.2.0 部署报告](../1.2.0/deployment.md)。

2026-11-18：Rust 部署端已同步 Python v2 的传感器处理与静止约束，新候选权重已纳入安装包。
默认权重继续保留；显式 `model_variant:=sim2real_v2` 才加载新候选。工程兼容性通过不改变模型精度验收结论。

## 部署端实现

- 静止检测：关节角跨度、dq/gyro 分位数、加速度 MAD、进入持续时间、退出滞回与运动快速释放；
  静止门控不再依赖网络预测速度大小。阈值可在 `config/runtime.yaml` 配置。
- 固定组帧：时间加权 IMU，关节/重力/yaw 插值，固定 20 ms 网格，丢包后逐帧处理所有完整区间。
- 时间：默认展开 `LowState.tick`，忽略重复，处理 uint32 溢出；跳变或超过 100 ms 间隔重置。
  ROS 消息 stamp 对应实际特征帧，并按首包 ROS 到达时间锚定。设备采样与传输抖动不再混用。
- 传感器适配：SDK 原始绝对角度，八个髋膝关节映射；安装旋转、零位/比例、四元数变换、杆臂角加速度和向心项。
  根据 ONNX 元数据选择 IMU 目标位置。拒绝 relative 角度、torso IMU、非法外参/四元数/模型约定。
- 诊断：`/g1/odom/diagnostics` 发布 JSON，含原始/门控速度、静止程度、判定原因和统计量、模型路径及时间来源。
- reset 同时重置姿态标定、组帧、静止、积分、协方差、适配器历史与设备时钟。
- 安装：保留默认模型，另安装 `models/sim2real_v2/`；launch 支持模型、参数文件、时间来源和 tick 周期。
  deb 服务通过 `/etc/default/legged-neural-odometry` 的 `G1_ODOM_MODEL_PATH` 与 `G1_ODOM_PARAMS_FILE` 配置。

训练扰动与连续 2/4/8 秒位移监督是训练流程，部署端加载其产出的权重，无需重复在线计算训练损失。

## 容器与验证结果

镜像：`ros:humble-ros-base`，digest `sha256:d9f14e84747bea639a65e00cf871d2c68ae55385d2acf6239614de0cadb41dcc`。
容器：`g1-odom-humble-check`；Ubuntu 22.04 / ROS 2 Humble / amd64，Rust 1.100.0，ONNX Runtime 1.31.1。
主机不需要安装 ROS2；源码挂载在容器 `/workspace`。

1. `colcon build` 完整编译两个包 `unitree_hg` 与 `legged_neural_odometry`，通过。
2. 容器内 `cargo test --locked`：8 项通过。Python 对照覆盖新旧权重的规则输入与抖动/丢包/噪声/启停/yaw 跨界；
   另对照两个 IMU 目标位置的旋转、杆臂、编码器标定输出，并检查异常采样不消耗历史、设备 tick、静止门控和 ROS 协方差映射。
3. 构建 `.deb` 并在容器 `dpkg -i` 安装，通过；新旧 ONNX 文件与源码产物逐字节一致。
4. 对安装后的包使用真实 DDS `/lowstate` → Rust 节点 → `/g1/odom` 和诊断话题回归：每个模型 262 帧与 Python 对齐。
5. 安装后的服务入口脚本分别加载新旧模型，通过；相对角度、torso IMU、反射矩阵配置被明确拒绝。

| 已安装模型 | 最大速度差 (m/s) | 最大 XY 位姿差 (m) | 静止原始速度 (m/s) | 静止门控后速度 (m/s) |
|---|---:|---:|---:|---:|
| 原默认 | 5.96e-8 | 2.50e-8 | 0.08769 | 1.37e-6 |
| v2 候选 | 8.94e-8 | 2.51e-8 | 0.09494 | 1.48e-6 |

以上来自合成输入，不代表真机定位精度。两种模型还通过了 uint32 tick 溢出、到达时间抖动、固定帧时间、
带 dq 尖峰的持续静止、真实关节变化立即释放和 reset 后必须重新标定的检查。

原始记录：[话题回归](ros2_smoke.json)、[服务与配置检查](ros2_service_checks.json)、[构建与源码快照](ros2_build.json)。

## 部署方式

```bash
# 在 ROS2 Humble 环境重新编译安装（或安装本次生成的 amd64 deb）。
colcon build --base-paths ros2 --packages-select unitree_hg legged_neural_odometry
source install/setup.bash

# 默认原权重，已使用新版运行时。
ros2 launch legged_neural_odometry legged_neural_odometry.launch.py

# 新候选权重。
ros2 launch legged_neural_odometry legged_neural_odometry.launch.py model_variant:=sim2real_v2
ros2 topic echo /g1/odom/diagnostics
```

参数和服务切换示例见[使用文档](../../docs/zh-CN/usage.md#ros2-v2-部署与参数)。使用服务时避免同时启动第二个相同话题发布者。

## 复现容器内检查

保留的容器可用 `docker start g1-odom-humble-check` 启动，然后：

```bash
docker exec g1-odom-humble-check bash -lc '
  source /opt/ros/humble/setup.bash
  source /opt/legged-neural-odometry/setup.bash
  export PATH=/root/.cargo/bin:$PATH
  cargo test --locked --manifest-path ros2/legged_neural_odometry/Cargo.toml
'

docker exec -e ROS_DOMAIN_ID=88 -e ROS_LOCALHOST_ONLY=1 g1-odom-humble-check bash -lc '
  source /opt/ros/humble/setup.bash
  source /opt/legged-neural-odometry/setup.bash
  python3 scripts/ros2_smoke.py --report reports/sim2real_v2/ros2_smoke.json
'
```

黄金对照可在 Python 开发环境通过 `python ros2/legged_neural_odometry/tests/make_golden.py` 重新生成。

## 适用边界

- 默认 `tick_period_s=0.001` 是可配置的驱动约定，部署前必须确认实际 tick 单位与是否持续更新；不能拿回调到达时间冒充设备采样时间。
  字段定义可核对[官方 LowState.msg](https://github.com/unitreerobotics/unitree_ros2/blob/master/cyclonedds_ws/src/unitree/unitree_hg/msg/LowState.msg)。
- 单个 LowState 只有共同 tick，无法证明内部 IMU/编码器的独立采样同步。驱动应先对齐；独立传感器流的时间差检查不能由共同 tick 替代。
- 首包到达时间锚定不等于设备与 ROS 时钟的绝对同步。跨设备融合仍需实际时钟同步与延迟测量。
- 没有连接或控制真实机器人；未进行长时间硬件录包、实际安装外参或静止阈值标定。
- 本次实际构建与运行的是 amd64；没有声称完成 ARM64 真机或 ARM64 容器运行验证。
- 候选仍未通过全部标称精度和协方差覆盖验收，见 [acceptance.json](acceptance.json)；保留默认模型。
- 候选训练时的 `implementation.json` 保持历史快照；新增 `ros2_build.json` 单独记录部署移植，不改写训练来源。


## 版本定名 1.2.0

Python 项目与运行时版本、Rust crate 与 Cargo.lock、两个 ROS2 包均统一为 `1.2.0`。
重新在 Humble 容器构建 `dist/legged-neural-odometry_1.2.0_amd64.deb`，从 `1.0.0` 升级安装成功，
8 项 Rust 测试通过，新旧模型均可启动。此次只有版本和发布文档变化，模型文件保持原哈希。
上文完整 DDS 话题回归是在版本定名前运行；其结果保留，新增版本已单独验证编译、升级、核心回归与启动。
原构建快照归档为 [ros2_build_1.0.0.json](ros2_build_1.0.0.json)，当前快照为 [ros2_build.json](ros2_build.json)。
