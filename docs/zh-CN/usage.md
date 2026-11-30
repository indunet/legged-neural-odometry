[English](../usage.md) | **简体中文**

# 使用方法

## 1.2.0 SDK 接入

静止检测、固定频率组帧和 SDK 适配已更新。默认 `Odometry()` 与 ROS2 共用包内 1.2.0 新权重：

```python
from g1_odom.runtime import Odometry

odom = Odometry()  # 1.2.0: ROS2 package model
adapter = odom.sensor_adapter()  # 按当前模型元数据选择 IMU 目标位置

# t_device：设备采样时间，单调秒；不要用网络回调的到达时间代替。
# low_state：G1 SDK LowState；输入原始 motor_state.q/dq 与 imu_state。
sample = adapter.from_low_state(low_state, t_device)
result = odom.update(sample)
```

适配器使用髋膝电机索引 `[0,1,2,3,6,7,8,9]`；要求 rad/rad/s 的绝对关节角，不能减行走策略默认姿态。
`angle_convention='relative'` 会被明确拒绝；数值本身无法可靠区分已经减过默认姿态的角度。
SDK 四元数约定为 wxyz；先完成传感器到骨盆的旋转，再计算骨盆 yaw。

默认物理安装位置为官方 XML 的 `[0.04525,0,-0.08339] m`，必须按实际机器确认。
可通过 `rotation_pelvis_sensor`、`imu_position`、`joint_zero`、`joint_scale` 传入已知外参和标定值。
适配器根据模型目标位置处理角加速度/向心加速度杆臂项：v1 目标为骨盆原点，1.2.0 模型目标为原有骨盆 IMU。
首次没有角加速度历史，后续用相邻设备时间样本计算；高噪声陀螺的微分仍可能降低杆臂补偿质量。
躯干 IMU 会明确拒绝，需先结合动态腰部运动学转换，不能假设它刚性固定在骨盆上。

异步 IMU/编码器可传 `imu_t`、`joint_t`。默认允许的相对时间差为 4 ms，超限拒收，不能通过统一改写时间戳冒充同步。
这一步验证已对齐的数据，独立异步流应先按各自设备时间缓存/对齐，再交给适配器。
已有正确坐标和模型目标位置下的八关节 `SensorSample` 也可直接调用 `update`。

组帧采用固定 20 ms 设备时间网格：IMU 按时间加权，关节/重力/yaw 插值；跨丢包会顺序处理所有完整帧，返回最新结果。
`result['t']` 为特征帧时刻，可能略早于最新传感器包。丢失的高频信息无法通过插值恢复，应保持原始高频输入。

静止排查请记录 `raw_velocity`、`stationary_degree`、`stationary_diagnostics` 和门控后的 `velocity`。
`stationary_diagnostics` 含关节角跨度、关节速度 P90、陀螺 P90、加速度 MAD 标准差与判定原因。
可用 `Odometry(stationary_config={...})` 配置 `dq_max`、`gyro_max`、`accel_std_max`、`q_span_max`、`q_step_max`、`dwell_s`；
默认值来自本次仿真回归，不能视为已经完成真机标定。进入静止需要完整窗口和持续时间，明确运动会释放零速约束。
持续静止的零速修正不再受网络速度大小限制；恒速被搬运/无关节运动的滑动仅靠这些传感器仍可能不可观测。

完成对照后，按用户要求统一采用新权重作为默认；此前标称直行、弧线退化与覆盖率不足的记录继续保留，不能解释为已经通过真机精度验收。见
[1.2.0 部署报告](../../reports/1.2.0/deployment.md)。

Rust ROS2 节点已同步上述预处理、静止门控与传感器适配行为。真机部署需重新编译安装节点，不能只替换 ONNX 权重。

## 推理接口

```python
from g1_odom.runtime import Odometry
from g1_odom.sensors import SensorSample

odom = Odometry()            # 默认 ros2/legged_neural_odometry/models/estimator.onnx；也可传成员列表 + calibration='ros2/legged_neural_odometry/models/calibration.json'
# yaw 是硬件 IMU 输出、已变换到骨盆坐标系的姿态 yaw，单位 rad，例如 low_state.imu_state.rpy[2]（需核对安装坐标系）。
result = odom.update(SensorSample(t, gyro, accel, q, dq, imu_yaw=yaw, imu_yaw_t=t))
# result: None（尚未就绪／未形成新帧）或
# {t, velocity: [vx, vy], pose: [x, y, yaw], stationary, ready, latency_us,
#  velocity_cov,   # [vx, vy] 2x2 行优先
#  pose_cov,       # [x, y, yaw] 3x3 行优先，对应返回的 pose，可直接映射到 ROS 协方差
#  uncertainty,    # {'aleatoric_std', 'epistemic_std', 'epistemic_speed_std'}
#  quality}        # 'ok' | 'warn' | 'alarm'：1 秒平滑的种子间分歧对比验证集 P99 / P99.9
```

## 输入约定

- 时间戳为单调递增秒；IMU 单位 rad/s、m/s²，竖直静止时比力约为 `[0, 0, +9.81]`。传感器坐标 x 前、y 左、z 上。
- q/dq 是八个髋膝关节，单位 rad、rad/s；顺序见 `g1_odom.common.JOINTS`（左右腿依次 hip_pitch、hip_roll、hip_yaw、knee）。
- 传感器 500 Hz，网络特征 50 Hz。归一化包含在 ONNX 内，特征名、采样率、窗口、标签坐标系与校准参数写入模型元数据。
- v1 权重的模拟 IMU 位于骨盆原点；1.2.0 模型使用模型原有骨盆 IMU，位置写入模型元数据。两者坐标轴均与骨盆一致；按目标位置处理外参与杆臂效应。
- 速度位于重力对齐的骨盆航向坐标系；位姿相对启动就绪时刻，yaw 以首次就绪时为零点，连续处理 ±π 跨界。
- `imu_yaw` 缺失或非法时报错，不会退回陀螺积分；`imu_yaw_t` 不能晚于样本，也不能比样本旧超过 20 ms（这是拒收上限，不是推荐延迟）。
- 网络重力特征由原始陀螺与加速度构造，需要至少 0.75 秒连续静止完成标定；仿真开头用固定支架提供 1 秒静止。

## 不确定度与使用限制

- `yaw_drift_deg_min` 默认 1°/min，接真机时应换成 IMU 实测值。
- 协方差只在训练分布内校准过；`quality` 为 warn/alarm 时，融合端应降低里程计权重或只把它当作告警。
- 跌倒后应停止或重置里程计。

## 发布文件

`ros2/legged_neural_odometry/models/` 下（`releases/` 仅保留历史 v1 对照模型）：

- `estimator.onnx`：三种子集成，输入 `features`（1 × 25 × 25），输出 `velocity`、`aleatoric_var`、`epistemic_var`；元数据 `calibration` 含校准参数。
- `members/estimator_seed{0,1,2}.onnx`：单个种子，输出 `velocity`、`log_var`。
- `calibration.json`、`model.json`（窗口与均值来源的验证集依据、标签／训练器／训练数据哈希）、`runtime.json`（输出字段约定）。
- `implementation.json`：发布时的实现文件哈希快照，仅作为训练时的历史记录，后续部署整合不会改写训练来源。

## Web 控制台

```bash
scripts/run_web.sh               # http://127.0.0.1:18078，可指定 --host 0.0.0.0 --port 18078
```

- **里程计**并排显示实时 MuJoCo 画面、估计轨迹和仿真真值。画面下方可调节 `vx`、`vy` 和 `wz`。
  页面显示水平误差、位置 1σ、估计质量与仿真时间，并绘制最近 15 秒的估计速度、水平误差和位置 2σ。
  点击「专注画面」或按 `H` 可以放大仿真画面。
- **训练与报告**显示数据采集进度、流程阶段和部署模型状态。可以启动、恢复或停止训练流程，
  并查看与当前部署模型哈希匹配的精度、不确定度覆盖率和在线回归结果。

![本地 MuJoCo 仿真与速度指令演示](../images/web_odometry.gif)

![训练进度与独立测试报告演示](../images/web_training.gif)

平地步行使用宇树官方 G1 velocity 策略（`assets/unitree_g1/policy.onnx`，普通 MuJoCo 加载，不需要 mjlab）。它只驱动仿真，与里程计网络无关。服务默认只监听本机，没有用户鉴权；
如需远程访问，可用 SSH 端口转发或指定监听地址。

## ROS 2 节点

`ros2/legged_neural_odometry` 是 ROS 2 Humble 节点。它订阅 `/lowstate`（`unitree_hg/msg/LowState`，reliable、keep-last 10），取 G1 SDK 关节下标 `0, 1, 2, 3, 6, 7, 8, 9`（左右腿的 hip_pitch、hip_roll、hip_yaw、knee）和 `imu_state` 的陀螺、加速度、四元数，转换到骨盆坐标并处理模型要求的杆臂。特征就绪后以约 50 Hz 发布 `/g1/odom`（`nav_msgs/Odometry`）。`frame_id` 默认 `odom`，`child_frame_id` 默认 `pelvis`。位姿相对首次就绪时刻。`twist.linear.x/y` 是航向系速度，`angular.z` 是闭合该帧的陀螺 z。重置服务是 `/legged_neural_odometry/reset`。

节点使用 `LowState.tick` 构造设备时间（`tick_period_s` 默认 0.001 秒，需核对驱动）。重复 tick 丢弃，溢出展开；跳变或间隔超过 100 ms 重置。
ROS 消息时间以首包到达时间锚定并跟随设备帧时间，不能代替绝对时钟同步。显式 `timestamp_source:=arrival` 可退回到达时间，并输出警告。非有限数据也会重置。静止标定完成前，以及窗口未满时，不发布里程计。加速度静止时应接近 9.81 m/s²；若一直不发布，日志里的加速度模长可以用来判断驱动是否把加速度发成了 g。

安装后的 systemd 服务不读取 `/home/unitree/unitree_ros2/setup.sh`。同样的三项在包内的 `/opt/legged-neural-odometry/g1_dds.sh`：`ROS_DOMAIN_ID=0`、`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`、CycloneDDS 只绑定 `enP8p1s0`。服务还设置 `HOME=/root` 和 `ROS_LOG_DIR=/var/log/legged-neural-odometry`。Humble 在没有 `HOME` 时无法展开 `~/.ros/log`，节点会在创建上下文时退出。

### 轨迹视图

在浏览器打开 `http://<机器人IP>:18088/`，即可查看 ROS 2 节点提供的轨迹仪表盘。俯视图的 x 轴向右、y 轴向上，网格单位为米。
轨迹按估计质量着色，`ok` 为薄荷绿、`warn` 为琥珀色、`alarm` 为粉红色。每约 0.5 m 有一个航向箭头，大标记显示当前位置和航向，圆点是起点。
大标记旁的半透明坐标框显示 x、y（米）和 yaw（度）。
可以拖动地图平移，使用滚轮或加减按钮缩放。双击地图、点击「自动适配」或在地图聚焦时按 `Home` 键，即可恢复自动取景。

读数区显示 x、y、yaw、航向系速度、估计质量和行走距离。状态标记区分静止标定、实时更新、数据停更和连接中断。
速度曲线中薄荷绿为 `vx`，淡紫色为 `vy`，右端是最新样本。系统在静止时也约每 100 ms 记录一次速度，
保留时长由 `trail_duration_s` 控制，最多保留 20,000 个样本。顶部语言按钮可切换中英文，浏览器会记住选择。

![ROS 2 轨迹页回放仿真里程计输出的动图](../images/ros2_trajectory.gif)

动图把 MuJoCo 传感器数据送入项目的 Python 估计器，再在 ROS 2 轨迹页回放估计结果。这是界面演示，并非真机或运行中的 ROS 2 节点录屏。
[查看静态截图](../images/ros2_trajectory.png)。

页面用短 `GET /api/trail` 请求轮询（每 200 ms 一次，一次请求一次响应，不用 WebSocket）。首次请求返回整段窗口，之后带 `since=<cursor>&epoch=<epoch>`，只返回比 cursor 新的轨迹点、速度点和当前位姿；`oldest_t` 与 `oldest_speed_t` 告诉页面该丢掉哪些旧点和旧速度。估计器重置（重置服务、间隔超过 100 ms、时间倒退）会清空轨迹并让 `epoch` 加一，页面随之重新开始。只保留当前这一段，没有历史和回放。`curl 'http://<机器人IP>:18088/api/trail'` 返回同样的 JSON（`points` 为 `[x, y, yaw, t_ms, quality, path_m]`，quality 0/1/2 对应 ok/warn/alarm；`speeds` 为 `[t_ms, vx, vy]`）。

保留多少轨迹可以配置，两个限度同时生效，先到的那个起作用：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `trail_length_m` | `50.0` | 保留的路径长度，单位米；`0` 表示不按距离裁 |
| `trail_duration_s` | `120.0` | 从最新点往回保留的时间，单位秒；`0` 表示不按时间裁 |
| `web_enable` | `true` | 是否提供网页 |
| `web_bind` | `0.0.0.0` | 监听地址 |
| `web_port` | `18088` | 监听端口 |

机器人移动 2 cm 或转过约 2° 才记一个点，无论限度怎么设，最多保留 20000 个点。页面使用节点配置的窗口，不再输入距离或时间。「重置轨迹」向 `POST /api/reset` 清空已画轨迹、速度曲线和已走距离，`epoch` 加一后从当前位置重新绘制。这个按钮不调用估计器重置服务，`/g1/odom` 的位姿保持连续。`GET /api/trail?length_m=&duration_s=` 仍可把单次请求收窄到不超过节点限度；`length_m` 只缩短轨迹，速度曲线跟随 `duration_s`。服务没有鉴权，请只在可信网络里使用，或把 `web_bind` 设为 `127.0.0.1` 再用 SSH 端口转发。端口被占用时节点会打日志并继续发布里程计，只是没有网页。示例：`ros2 run legged_neural_odometry legged_neural_odometry --ros-args -p web_bind:=127.0.0.1 -p trail_length_m:=20`。

`unitree_hg` 消息定义放在 `ros2/unitree_hg`，只含 `LowState`、`IMUState`、`MotorState`，字段与宇树 `/lowstate` 一致。编译、打包和运行都不再依赖 `uqi-r11-robot-interface`。宇树侧升级 `LowState` 字段时，要同步更新这份拷贝，否则反序列化会错位。

开发机上只需 source ROS 2 Humble：

```bash
colcon build --base-paths ros2 --packages-select unitree_hg legged_neural_odometry
source install/setup.bash
ros2 launch legged_neural_odometry legged_neural_odometry.launch.py
```

打包、安装和卸载（也可以直接从 GitHub 发布页下载 amd64 / arm64 的 deb，由 `.github/workflows/release.yml` 在发布 Release 时构建）：

```bash
bash scripts/build-deb.sh      # 输出到 dist/
sudo dpkg -i dist/legged-neural-odometry_1.2.1_humble_$(dpkg --print-architecture).deb
sudo dpkg -r legged-neural-odometry
```

deb 装到 `/opt/legged-neural-odometry`，包名和服务都是 `legged-neural-odometry`。安装结束后 `legged-neural-odometry.service` 会启动；`/lowstate` 还没有数据时节点保持运行。卸载会停掉服务并取消开机启动。版本号来自 `pyproject.toml`，当前是 1.2.1；构建会检查它与 `Cargo.toml`、`package.xml` 一致。


## ROS2 1.2.1 部署与参数

重新编译安装后，节点默认读取包内 `models/estimator.onnx`，直接启动即可：

```bash
ros2 launch legged_neural_odometry legged_neural_odometry.launch.py
ros2 topic echo /g1/odom/diagnostics
```

普通 launch 与打包服务均加载新版默认权重。可传 `model_path:=/绝对路径/estimator.onnx` 指定权重，
或 `params_file:=/绝对路径/runtime.yaml` 指定参数；模板在 `ros2/legged_neural_odometry/config/runtime.yaml`。
传感器必须提供原始绝对关节角，以及有效的 wxyz IMU 四元数；节点按安装旋转转换到骨盆后提取 yaw，不再直接取 `rpy[2]`。
IMU 目标位置由当前 ONNX 元数据选择，旧权重转到骨盆原点，1.2.0 模型使用原有骨盆 IMU。
静止阈值使用 `stationary_dq_max`、`stationary_gyro_max`、`stationary_accel_std_max`、`stationary_q_span_max`、
`stationary_q_step_max`、`stationary_dwell_s`、`stationary_tau` 配置；修改 YAML 后重启节点。

默认假定一个 tick 为 1 ms，需通过驱动/录包确认；若一直为零或单位不同，应修复驱动或设置正确 `tick_period_s`。
一个 `LowState` 只有共同 tick，无法验证内部 IMU/编码器的独立采样偏差，驱动需先完成同步。
ROS 适配器的时间差检查只对实际提供的独立时间有效，不能把同一个 tick 当作已经证明内部同步。

`.deb` 服务也直接使用 1.2.0 新模型。单元会依次 source `/opt/ros/humble/setup.bash`、包内 `g1_dds.sh` 和 `setup.bash`，再用打包的 `estimator.onnx` 作为 `model_path` 启动节点，并设置 `HOME=/root` 和 `ROS_LOG_DIR=/var/log/legged-neural-odometry`。然后 `sudo systemctl restart legged-neural-odometry`。使用该服务时应避免同时启动另一个发布同一话题的节点。
默认模型仍有已记录的标称误差回退与覆盖率不足；统一部署不改变这些评测事实。Humble 容器验证见
[1.2.0 部署报告](../../reports/1.2.0/deployment.md)。
