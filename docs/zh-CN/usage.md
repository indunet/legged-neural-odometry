[English](../usage.md) | **简体中文**

# 使用方法

## 推理接口

```python
from g1_odom.runtime import Odometry
from g1_odom.sensors import SensorSample

odom = Odometry()            # 默认 releases/estimator.onnx；也可传成员列表 + calibration='releases/calibration.json'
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
- 模拟 IMU 位于骨盆原点，姿态与骨盆一致；接真实 IMU 时需按外参变换，有位置偏置时要处理杆臂效应。
- 速度位于重力对齐的骨盆航向坐标系；位姿相对启动就绪时刻，yaw 以首次就绪时为零点，连续处理 ±π 跨界。
- `imu_yaw` 缺失或非法时报错，不会退回陀螺积分；`imu_yaw_t` 不能晚于样本，也不能比样本旧超过 20 ms（这是拒收上限，不是推荐延迟）。
- 网络重力特征由原始陀螺与加速度构造，需要至少 0.75 秒连续静止完成标定；仿真开头用固定支架提供 1 秒静止。

## 不确定度与使用限制

- `yaw_drift_deg_min` 默认 1°/min，接真机时应换成 IMU 实测值。
- 协方差只在训练分布内校准过；`quality` 为 warn/alarm 时，融合端应降低里程计权重或只把它当作告警。
- 跌倒后应停止或重置里程计。

## 发布文件

`releases/` 下：

- `estimator.onnx`：三种子集成，输入 `features`（1 × 25 × 25），输出 `velocity`、`aleatoric_var`、`epistemic_var`；元数据 `calibration` 含校准参数。
- `members/estimator_seed{0,1,2}.onnx`：单个种子，输出 `velocity`、`log_var`。
- `calibration.json`、`model.json`（窗口与均值来源的验证集依据、标签／训练器／训练数据哈希）、`runtime.json`（输出字段约定）。
- `implementation.json`：发布时的实现文件哈希快照，路径为目录整理前的布局（`g1_odom/…`、`web/…`），仅作历史记录。

## Web 控制台

```bash
scripts/run_web.sh               # http://127.0.0.1:18078，可指定 --host 0.0.0.0 --port 18078
```

页面分两页：

- 「里程计」页：整个页面背景就是实时 G1 平地仿真画面（MuJoCo 离屏渲染，1280×720、15 帧/秒，以 MJPEG 视频流 `/api/stream` 推送）；
  速度指令、轨迹、速度曲线、水平误差与 2σ 曲线、位置 1σ 和估计质量以半透明面板悬浮在画面上。右上角按钮或按 `H` 键可隐藏／显示面板。
- 「训练与报告」页：数据、流程阶段与发布状态，可启动／停止流程，并显示精度、不确定度覆盖率和在线回归结果。

平地步行使用宇树官方 G1 velocity 策略（`assets/unitree_g1/policy.onnx`，普通 MuJoCo 加载，不需要 mjlab）。它只驱动仿真，与里程计网络无关。服务默认只监听本机，没有用户鉴权；
如需远程访问，可用 SSH 端口转发或指定监听地址。

## ROS 2 节点

`ros2/legged_neural_odometry` 是 ROS 2 Humble 节点。它订阅 `/lowstate`（`unitree_hg/msg/LowState`，reliable、keep-last 10），取 G1 SDK 关节下标 `0, 1, 2, 3, 6, 7, 8, 9`（左右腿的 hip_pitch、hip_roll、hip_yaw、knee）和 `imu_state` 的陀螺、加速度、`rpy[2]`。特征就绪后以约 50 Hz 发布 `/g1/odom`（`nav_msgs/Odometry`）。`frame_id` 默认 `odom`，`child_frame_id` 默认 `pelvis`。位姿相对首次就绪时刻。`twist.linear.x/y` 是航向系速度，`angular.z` 是闭合该帧的陀螺 z。重置服务是 `/legged_neural_odometry/reset`。

`LowState` 没有时间戳，节点用自己的时钟。间隔超过 100 ms、时间倒退或出现非有限值时重置估计器。静止标定完成前，以及窗口未满时，不发布里程计。加速度静止时应接近 9.81 m/s²；若一直不发布，日志里的加速度模长可以用来判断驱动是否把加速度发成了 g。

安装后的 systemd 服务不读取 `/home/unitree/unitree_ros2/setup.sh`。同样的三项在包内的 `/opt/legged-neural-odometry/g1_dds.sh`：`ROS_DOMAIN_ID=0`、`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`、CycloneDDS 只绑定 `enP8p1s0`。服务还设置 `HOME=/root` 和 `ROS_LOG_DIR=/var/log/legged-neural-odometry`。Humble 在没有 `HOME` 时无法展开 `~/.ros/log`，节点会在创建上下文时退出。

### 轨迹视图

节点同时提供一个小网页，用来快速判断里程计是否靠谱：浏览器打开 `http://<机器人IP>:18088/`。页面是俯视图（x 向右、y 向上，网格标注单位为米），画当前这一段行走的估计轨迹。`quality` 为 `ok` 的线段是蓝色，`warn` 橙色，`alarm` 红色；轨迹上约每 0.5 m 一个小箭头，当前位姿处一个大的红色箭头，表示航向（yaw），绿点是起点。角上的面板显示 x、y、yaw、航向系速度、估计质量和已走距离。静止标定完成前页面显示“等待静止标定”。

页面用短 `GET /api/trail` 请求轮询（每 200 ms 一次，一次请求一次响应，不用 WebSocket）。首次请求返回整段窗口，之后带 `since=<cursor>&epoch=<epoch>`，只返回比 cursor 新的点和当前位姿；`oldest_t` 告诉页面该丢掉哪些旧点。估计器重置（重置服务、间隔超过 100 ms、时间倒退）会清空轨迹并让 `epoch` 加一，页面随之重新开始。只保留当前这一段，没有历史和回放。`curl 'http://<机器人IP>:18088/api/trail'` 返回同样的 JSON（`points` 为 `[x, y, yaw, t_ms, quality, path_m]`，quality 0/1/2 对应 ok/warn/alarm）。

保留多少轨迹可以配置，两个限度同时生效，先到的那个起作用：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `trail_length_m` | `50.0` | 保留的路径长度，单位米；`0` 表示不按距离裁 |
| `trail_duration_s` | `120.0` | 从最新点往回保留的时间，单位秒；`0` 表示不按时间裁 |
| `web_enable` | `true` | 是否提供网页 |
| `web_bind` | `0.0.0.0` | 监听地址 |
| `web_port` | `18088` | 监听端口 |

机器人移动 2 cm 或转过约 2° 才记一个点，无论限度怎么设，最多保留 20000 个点。页面上有两个输入框（“最近 N 米 / N 秒”），通过 `?length_m=&duration_s=` 看更短的一段；请求只能收窄窗口，不会超过节点的限度。服务没有鉴权，请只在可信网络里使用，或把 `web_bind` 设为 `127.0.0.1` 再用 SSH 端口转发。端口被占用时节点会打日志并继续发布里程计，只是没有网页。示例：`ros2 run legged_neural_odometry legged_neural_odometry --ros-args -p web_bind:=127.0.0.1 -p trail_length_m:=20`。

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
sudo dpkg -i dist/legged-neural-odometry_1.0.2_humble_$(dpkg --print-architecture).deb
sudo dpkg -r legged-neural-odometry
```

deb 装到 `/opt/legged-neural-odometry`，包名和服务都是 `legged-neural-odometry`。安装结束后 `legged-neural-odometry.service` 会启动；`/lowstate` 还没有数据时节点保持运行。卸载会停掉服务并取消开机启动。版本号来自 `pyproject.toml`，当前是 1.0.2；构建会检查它与 `Cargo.toml`、`package.xml` 一致。
