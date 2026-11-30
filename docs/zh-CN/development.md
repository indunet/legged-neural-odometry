[English](../development.md) | **简体中文**

# 开发与复现

## 环境

```bash
bash scripts/setup.sh            # Python 3.12、uv、Linux；默认 CPU 版 PyTorch，不需要 NVIDIA 驱动
sudo apt install libosmesa6      # MuJoCo 离屏渲染（无 GPU 时）
.venv/bin/python -m g1_odom fetch --verify
```

有匹配驱动的 NVIDIA GPU 时用 `bash scripts/setup.sh --cuda` 安装 CUDA 版 PyTorch。
依赖只在 `pyproject.toml` 中声明；脚本以可编辑模式安装本包（`pip install -e ".[dev]"`），并校验 `assets/unitree_g1/`。
项目使用 `src/` 布局，子进程通过 `python -m g1_odom...` 启动，因此需要先完成可编辑安装。
`pyproject.toml` 中的可选依赖：`sim`（MuJoCo 仿真）、`train`（PyTorch/ONNX 训练）、`dev`（测试与浏览器冒烟测试）。

G1 模型和步行策略放在 `assets/unitree_g1/`，来源与校验和记录在 `configs/assets.lock.json`。
`scripts/fetch_assets.py` 只做校验，不再克隆外部仓库。仿真用普通 MuJoCo 加载这些文件，不安装 mjlab。

本地资源配置：复制 `configs/resources.example.json` 为 `configs/resources.json`（Git 忽略）。
默认 `device` 为 `cpu`，`render_gl` 为 `osmesa`。有 GPU 时可把 `render_gl` 设为 `egl` 并设置 `render_gpu`。
`render_width`、`render_height`、`render_fps`（默认 15，按真实时间计）控制 Web 实时画面；
`render_shadows`（默认 `false`）开启阴影和 4 倍 MSAA，在 `osmesa` 下每帧约多 250 ms，建议只在 `egl` 下开启。
已经设置的 `MUJOCO_GL` 环境变量优先于配置文件。

## 复现完整流程

v2 的数据、检查点、报告、候选权重与原始 v1 分开。下面命令选择独立工作目录，避免不同数据规模或训练配方复用同一检查点：

```bash
# 完整配方：3110 条新轨迹，三个种子，40×600 steps，含 2/4/8 秒位移损失。
G1_ODOM_ARTIFACT_ROOT="$PWD/outputs/full_v2" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m g1_odom run --device cpu --skip-online

# 本次已完成的 bounded 配方：270 条，均值 16×100，batch 256，旧均值权重微调；方差 4×80。
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m g1_odom run --development --device cpu --skip-online

# 对照固定版本旧实现与新运行时/候选，含 60 秒静止和 30 秒慢走/启停/扰动。
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python scripts/verify_sim2real_v2.py --workers 4
```

`G1_ODOM_ARTIFACT_ROOT` 只改变生成数据和训练产物的位置；第三方模型与源码仍从仓库读取。
未设置时，v2 数据在 `data/g1_planar_v2/`，检查点在 `runs/sim2real_v2/`，报告在 `reports/sim2real_v2/`，
候选在 `outputs/training/models/`。训练与校准不会自动覆盖 `ros2/legged_neural_odometry/models/` 中的部署权重。
`--development` 的各阶段恢复都应保留同一标志。完整配方耗时取决于 CPU/GPU 和采样资源，不能把 270 条验证当作完成了 3110 条重训。

## 分阶段命令

```bash
# 采集（已有且配置一致的轨迹直接复用）→ 数据审计 → 标签审计 → 训练 → 校准 → 测试；每个阶段都可中断后恢复
.venv/bin/python -m g1_odom run --device cpu
# 单独执行某个阶段
.venv/bin/python -m g1_odom run --stage evaluate --skip-online
```

阶段为 `collect`、`audit`、`labels`、`train`、`calibrate`、`evaluate`。训练只接受对应 v2 工作目录的数据；
检查点记录标签、训练器、传感器处理、轨迹损失、数据哈希与实际配方，不一致时拒绝复用。
一次使用一张 GPU 或 CPU、最多 8 个采样进程。

检查点记录源码内容哈希，仅调整格式也可能使其失效。采样默认最多 8 个进程，可通过 `workers` 或 `--workers` 调小。
候选实现哈希是训练时的历史快照，合并后应另行验证运行时兼容性。Rust ROS2 已完成移植，并在 Humble Docker 中通过编译与真实话题回归，见 [验证报告](../../reports/sim2real_v2/ros2_integration.md)。

## 测试

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest
PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/browsers" .venv/bin/python scripts/web_smoke.py
```

浏览器冒烟测试需要 Playwright 及其 Chromium：`PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/browsers" .venv/bin/playwright install chromium`。
截图写入 `docs/images/`，结果写入 `reports/web_smoke.json`。
部分测试需要 `assets/unitree_g1/`（`fetch --verify`）或 `data/g1_planar/`，缺少数据的测试会自动跳过。

安装 `.[sim]` 和 `playwright` 后，可用以下命令重录三个页面的 PNG 和 GIF：

```bash
OPENBLAS_NUM_THREADS=1 PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/browsers" .venv/bin/python scripts/capture_docs.py
```

脚本使用本地 MuJoCo 渲染和当前模型的评估报告，不会启动训练，也不需要运行 ROS 2 节点。
如果使用 EGL 做无界面渲染，可设置 `MUJOCO_GL=egl`。

## Git

训练数据、依赖、检查点和运行文件都被 Git 忽略；`assets/unitree_g1/`、发布的 ONNX、源码、配置、报告可以纳入 Git。

## 发布

发布带 `vX.Y.Z` 标签的 GitHub Release 时，`.github/workflows/release.yml` 会分别为 ROS 2 Humble 和 Jazzy 构建
amd64、arm64 两种架构的 deb，并把四个包、各自的 `.sha256`、`estimator.onnx` 和 `calibration.json` 挂到该 Release。
手动运行只生成 Actions 构建产物，不上传 Release 附件。版本检查和本地打包步骤见 [CONTRIBUTING.md](../../CONTRIBUTING.md)。
