# 用 LeRobot ACT 在 MuJoCo 中训练 SO-101 抓放积木

任务是用 SO-101 夹起桌上的红色积木，搬到固定的绿色托盘上方，松开夹爪并抬高，让积木稳定留在托盘里。示范用 Linux 手柄采集，训练和策略回合都在本机运行。本项目的校准指检查仿真零位、关节和手柄映射。

## 目录与运行方式

以下命令均从 `VLA_learning/` 根目录执行。

要了解示范怎样进入模型，以及时序集成怎样合并动作预测，可先读 [ACT 工程概览](PROJECT_OVERVIEW.md)。

```text
ACT/
├── README.md           # 从仿真校准到策略部署的操作指南
├── requirements.txt    # 固定 LeRobot、MuJoCo 和 PyTorch 等依赖版本
├── configs/
│   └── train.json      # lerobot-train 读取的数据路径、ACT 参数和检查点设置
├── evaluate.py         # 加载 ACT 检查点，在 MuJoCo 中执行闭环评估
├── plot_loss.py        # 读取初训和续训日志，绘制训练 loss 曲线
└── outputs/            # 存放预览、训练日志、检查点、loss 图和评估视频
```

仿真场景、手柄输入、示范数据和下载缓存位于工作区根目录，供各策略复用。

| 位置 | 内容 |
| --- | --- |
| `gamepad.py` | Linux 手柄识别、后台事件读取、轴校准和按键事件 |
| `sim/so101/` | SO-101 场景、手柄逆运动学、LeRobotDataset 录制与动作回放 |
| `datasets/` | ACT 和 Diffusion Policy 共用的 LeRobotDataset 示范，包含双相机 v2 和 v3 数据 |
| `env.sh`、`.cache/` | Hugging Face、LeRobot、PyTorch 和 pip 的共享缓存 |

## 0. 准备环境

使用 Linux 和名为 `vla` 的 Conda 环境，环境内运行 Python 3.11。遥操作、录制和窗口回放需要有可用的桌面会话，并且当前用户能读取手柄的 `/dev/input/event*` 节点。安装依赖和首次下载模型需要联网。数据和检查点默认保存在本地。

如果已经创建了 `vla` 且下载过模型，在项目根目录执行 `conda activate vla` 和 `source env.sh`，然后直接进行校准。如果 Bash 尚未加载 Conda，可按实际安装位置加载初始化脚本。

```bash
# 在当前 Bash 中加载 Miniconda 的激活命令
source ~/miniconda3/etc/profile.d/conda.sh
```

```bash
# 创建使用 Python 3.11 的 Conda 环境
conda create -n vla python=3.11 pip
# 切换到项目环境
conda activate vla
# 加载项目的共享缓存路径
source env.sh
# 为 RTX 4060 Laptop 安装 CUDA 版 PyTorch 和 torchvision
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
# 安装 ACT 仿真和训练所需的依赖
python -m pip install -r ACT/requirements.txt
# 下载固定版本的 SO-101 模型和网格
python -m sim.so101 assets
```

只需 CPU 验证时，把 PyTorch 下载索引换为 `https://download.pytorch.org/whl/cpu`，并在训练和评估中选择 CPU。

检查依赖和驱动。

```bash
# 查看 NVIDIA 显卡和驱动状态
nvidia-smi
# 确认库版本及 PyTorch 能否使用 CUDA
python -c "import mujoco, lerobot, torch; print('MuJoCo', mujoco.__version__, 'LeRobot', lerobot.__version__, 'PyTorch', torch.__version__, 'CUDA', torch.cuda.is_available())"
```

打开新终端时，在项目根目录执行 `conda activate vla` 和 `source env.sh`。资产命令把固定版本的 SO-101 XML 和网格下载到项目缓存。ACT 第一次训练还会缓存 ResNet-18 权重。原始录制文件在根目录的 `datasets/`，检查点在 `ACT/outputs/`。

## 1. 校准仿真与手柄

先确认场景能加载。命令会打印初始关节值、动作上下限和末端坐标，也可保存策略相机画面。

```bash
# 检查仿真初始关节状态并保存固定相机预览
python -m sim.so101 calibrate --image ACT/outputs/calibration/front.png
# 列出已识别的手柄
python -m sim.so101 gamepads
# 实时检查摇杆轴向和按键映射
python -m sim.so101 calibrate --check-gamepad
```

在无窗口环境下，可用下面的命令生成预览。

```bash
# 用 EGL 无窗口渲染固定相机画面
MUJOCO_GL=egl python -m sim.so101 calibrate --image ACT/outputs/calibration/front.png
```

检查预览中积木、夹爪和托盘均可辨认。手柄检查会持续打印 XYZ 速度并显示按键事件，按 Ctrl+C 退出。松开摇杆时三轴应归零，分别拨动一次以确认每个方向。

| 默认输入 | 作用 | Linux 代码 |
| --- | --- | --- |
| 左摇杆推拉 | 夹爪沿世界 X 前后移动 | `ABS_Y`，1 |
| 左摇杆左右 | 夹爪沿世界 Y 左右移动 | `ABS_X`，0 |
| 右摇杆上下 | 夹爪沿世界 Z 升降，向上推为抬升 | `ABS_RY`，4 |
| A 或南键 | 关闭夹爪 | 304 |
| B 或东键 | 打开夹爪 | 305 |
| RB 或右肩键 | 重置回合 | 311 |

若手柄报告了不同的轴或按键码，可以用 `evtest` 查看实际 Linux 事件。在 `calibrate --check-gamepad`、`teleop` 和 `record` 中传入相同的配置。以下示例反转默认升降方向。习惯用原来的右摇杆横轴时，可加 `--axes 1 0 3`。

```bash
# 检查第 0 个手柄，反转升降方向并将死区设为 0.12
python -m sim.so101 calibrate --check-gamepad --gamepad-index 0 \
  --axes 1 0 4 --signs -1 -1 1 --deadzone 0.12
```

同时连接多只手柄时，可用列表中的 `--gamepad-index` 或明确的 `--gamepad-device /dev/input/eventN`。要按住左肩键才移动，可加 `--deadman-button 310`。如设备能列出但提示权限不足，检查设备节点的 ACL 和当前桌面会话对该手柄的访问权限。

## 2. 遥操作练习

```bash
# 从种子 0 的场景开始手柄抓放练习
python -m sim.so101 teleop --seed 0
```

窗口默认用自由视角同时显示桌面和固定相机 `front` 的外壳与镜头。左键拖动旋转视角，右键拖动平移，滚轮缩放。按 `F` 切换到固定相机画面，再按一次回到自由视角。手柄始终沿仿真世界的 XYZ 轴控制夹爪。

遥操作、录制和窗口回放时，右下角并排显示两路实时预览。左侧 `Front` 是桌外固定相机，右侧 `Wrist` 是随腕部移动的相机。可以用 `Wrist` 画面观察夹爪接近积木时的对位情况。

先将打开的夹爪移到积木正上方，再降低夹爪，让两侧夹指对准积木。关夹爪后向上推右摇杆，将积木抬起并搬到托盘中间上方，降低后松开夹爪，再上抬让积木自由落稳。终端显示“完成抓放”表示通过自动判定。按复位键可提前开始下一回合，按 Esc 或关闭窗口结束练习。精细对位困难时，可用 `--speed 0.05` 降低速度上限，单位为米每秒。

控制器以 30 Hz 把末端 XYZ 速度转换成关节位置目标，优先跟随位置、尽量让夹爪朝下，并固定腕部滚转角。到达运动边界时，反向拨动可以退回。积木须先抬离桌面，再释放并完整落入托盘，稳定约 0.4 秒才算成功。每回合最长 30 秒，从第一次拨动摇杆或操作夹爪计时。

托盘固定。当前积木中心的随机起点区域为 **12 × 12 cm**，世界坐标 X 为 15–27 cm，Y 为 −13.5 至 −1.5 cm。区域分成 3 × 3 格，每 9 个连续种子各覆盖一格，种子还决定格内位置。录制和遥操作用 `--seed` 指定首个种子（默认 `0`），批量评估用 `--seed-start` 指定首个种子（默认 `10000`）。

要扩大区域，在 `CUBE_SPAWN_HALF_RANGE` 中增大相应轴的**半宽**，单位为米，当前为 `[0.060, 0.060]`。中心取自场景 XML 中 `cube` 的初始 XY。修改范围或中心会改变同一种子的摆位。要复现旧录制的初始位置，回放时使用采集时的范围和场景配置。[摆位代码](../sim/so101/env.py) · [场景配置](../sim/so101/scene.xml)

## 3. 采集示范并检查数据

先录取 3 条成功回合作为试采。新录制的数据同步保存固定相机 `front` 和随腕部移动的 `wrist_cam`。夹爪操作、复位和手柄参数与遥操作阶段相同。

```bash
# 从种子 0 开始录制 3 条成功示范
python -m sim.so101 record --root datasets/so101_pick_place_trial \
  --repo-id local/so101_pick_place_trial --episodes 3 --seed 0

# 查看试采数据的回合数和字段，并导出两路首帧
python -m sim.so101 inspect --root datasets/so101_pick_place_trial \
  --image ACT/outputs/calibration/first_demo.png \
  --wrist-image ACT/outputs/calibration/first_demo_wrist.png

# 在仿真中回放第一条示范的动作
python -m sim.so101 replay --root datasets/so101_pick_place_trial --episode 0
```

成功时自动保存，复位和超时会丢弃当前尝试。达到回合数后会自动退出，也可用 Ctrl+C 或关闭窗口结束并写完已保存回合。每次录制使用一个新目录。需要更多示范时可从一个新的数据集版本开始。预览整段录像可用播放器打开数据集 `videos/` 下的 MP4。LeRobot v3 可能把多个回合装在同一个视频文件，按回合验证动作时请用 `replay --episode N`。没有桌面时可加 `--headless`，仍会输出物理回放是否成功。

验收时确认两路首帧图像均为 `(3, 240, 320)`，状态和动作各有 6 个分量。至少回放一个回合并确认积木进入托盘，随后检查两路视频。`record` 的默认目标是 `datasets/so101_pick_place_v2_dual`，该目录已保存 50 条双相机示范。新采集的 `datasets/so101_pick_place_v3_dual` 有 75 条示范、18,043 帧，可以直接检查并用于训练。继续采集时选一个尚不存在的数据集目录。

```bash
# 检查已采集的 v3 数据集的回合数和字段
python -m sim.so101 inspect --root datasets/so101_pick_place_v3_dual

# 如需新采一版，从种子 100 开始录制 25 条双相机示范到新目录
python -m sim.so101 record --root datasets/so101_pick_place_v4_dual \
  --repo-id local/so101_pick_place_v4_dual --episodes 25 --seed 100
```

两路相机均为 30 Hz。每条记录先读取关节状态和两路同一时刻的图像，再执行这一帧的动作。任务文本固定为 `Pick up the red cube and place it in the fixed green tray.`。

| 数据键 | 内容 |
| --- | --- |
| `observation.images.front` | 固定相机 RGB，采集为 320×240，写入 H.264 |
| `observation.images.wrist` | 腕部相机 RGB，使用模型中的 `wrist_cam`，采集为 320×240，写入 H.264 |
| `observation.state` | 当前五个关节角与夹爪开合 |
| `action` | 同一顺序的五个绝对关节目标和夹爪目标 |
| `sim.seed` | 回合初始种子，用于重建积木位置 |

向量顺序是 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`、`gripper`。五个关节使用度，夹爪用 0–100 表示可动范围，其中 0 为闭合。每次采集都生成标准 LeRobotDataset v3，可以将数据集目录直接交给 LeRobot 的扩散策略。后来适配其他策略时，这份数据能提供原始图像、关节目标、任务文本和可复现的回合起点。

## 4. 训练 ACT

先跑两步训练，确认 PyTorch 能读取视频、CUDA 能正常反向传播、LeRobot 能写出检查点。默认使用现有双相机数据，试采数据也可以通过 `--dataset.root` 和 `--dataset.repo_id` 指定。

```bash
# 用共享数据训练两步，验证读取、反向传播和检查点保存
lerobot-train --config_path=ACT/configs/train.json \
  --output_dir=ACT/outputs/so101_act_smoke \
  --steps=2 --log_freq=1 --save_freq=2
```

当前默认 CUDA、batch size 2，图像输入由数据集字段决定。若显存不足，先关闭仿真窗口，再用 `--batch_size=1`。无 CUDA 时可用 `--policy.device=cpu --batch_size=1 --num_workers=0` 验证数据和检查点读写。`train.json` 默认读取 `datasets/so101_pick_place_v2_dual`，新训练写入 `ACT/outputs/so101_act_v2_dual_retrain`。若手头有早期单相机示范，也可以将其存入 `datasets/`，再指定该数据的路径和仓库 ID。

用三条脚本生成的验证回合在 RTX 4060 Laptop 上实测，这一配置完成 16 步训练并写出检查点，训练进程的采样显存峰值约为 1.2 GB。这个数字对应短测试，真实训练以本次运行的显存占用为准。

```bash
# 创建训练产物和日志目录
mkdir -p ACT/outputs
# 让训练失败时的退出状态通过日志管道返回
set -o pipefail
# 按默认配置正式训练，并将终端输出保存为日志
lerobot-train --config_path=ACT/configs/train.json 2>&1 | tee ACT/outputs/so101_act_v2_dual_retrain.log
```

```bash
# 使用已采集的 v3 数据启动训练
lerobot-train --config_path=ACT/configs/train.json \
  --dataset.root=datasets/so101_pick_place_v3_dual \
  --dataset.repo_id=local/so101_pick_place_v3_dual \
  --output_dir=ACT/outputs/so101_act_v3_dual
```

默认训练 20,000 步，每 5,000 步和最后一步保存检查点。ACT 每次预测 30 步动作。训练目录已经存在时可以指定新的 `--output_dir`，或者用原检查点配置继续尚未完成的训练。

```bash
# 从最近的检查点恢复训练
lerobot-train \
  --config_path=ACT/outputs/so101_act_v2_dual_retrain/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
```

`checkpoints/last/pretrained_model/` 包含策略、预处理和后处理配置。部署时传整个目录，以便加载训练时的数据归一化参数。续训 v3 时，把上面命令的 `--config_path` 换成 `ACT/outputs/so101_act_v3_dual/checkpoints/last/pretrained_model/train_config.json`。续训存放在其他位置的 v2 检查点时，可用 `--dataset.root=datasets/so101_pick_place_v2_dual` 覆盖旧数据路径。

#### 绘制训练 loss

传入由 `tee` 保存的完整日志。同一次训练的初训和续训日志按时间顺序传入，续训日志里可以包含多次追加记录。只有初训日志时，传入一个文件即可。

```bash
# 将初训和续训画到同一张图上，横轴为累计训练步数
python -m ACT.plot_loss ACT/outputs/so101_act_v2_dual_retrain.log \
  ACT/outputs/so101_act_v2_dual_retrain_resume.log --output ACT/outputs/act_loss.png
```

浅色线显示日志中的 loss，深色线显示最近 10 条记录的移动平均。`log_freq=100` 时，移动平均覆盖约 1,000 步。正值默认使用对数纵轴，可加 `--linear` 切换为线性纵轴。

## 5. 部署并评估

先跑一个短回合，检查策略可以加载，并且相机观测能驱动仿真向前执行。评估按检查点读取一路或两路相机，评估录像使用固定视角。无窗口时使用 `MUJOCO_GL=egl`，CPU 安装加 `--device cpu`。

```bash
# 加载短训练检查点，运行最多 30 步并保存视频
MUJOCO_GL=egl python -m ACT.evaluate \
  --checkpoint ACT/outputs/so101_act_smoke/checkpoints/last/pretrained_model \
  --output ACT/outputs/eval_smoke --episodes 1 --max-steps 30 --video
```

两步训练的检查点只用于验证接口。评估正式检查点时，用完整回合和固定的留出种子区间。录制的种子在 0–9999，默认评估种子为 10000–10019。

```bash
# 用 20 个留出种子评估 v3 策略，并保存报告和视频
MUJOCO_GL=egl python -m ACT.evaluate \
  --checkpoint ACT/outputs/so101_act_v3_dual/checkpoints/last/pretrained_model \
  --output ACT/outputs/eval_so101_act_v3_dual --episodes 20 --seed-start 10000 --video
```

`summary.json` 中有检查点路径、成功数、成功率，以及每个种子的步数、是否抬起积木和积木最终坐标。MP4 以种子命名，可以对应检查夹偏、未抬升、移动中掉落或放置偏移。以后比较策略时保持模型资产版本、场景、相机、步数上限和留出种子一致。

### 在 MuJoCo 窗口手动摆放并测试

在 Linux 桌面终端运行以下命令。使用 CPU 时加 `--device cpu`。

```bash
MUJOCO_GL=glfw python -m ACT.evaluate --interactive \
  --checkpoint ACT/outputs/so101_act_v3_dual/checkpoints/last/pretrained_model
```

1. 白色虚线框默认隐藏。点击 `Show Range` 可在主视图显示当前种子采样区域，点击 `Hide Range` 收起。框内和框外的桌面空处都可以摆放积木，通过实际抓放测试判断策略在该点是否成功。左键拖动可旋转视角，右键拖动可平移，滚轮缩放。
2. 点击左上角的 `Start`。ACT 从当前摆位执行一次抓放，成功或达到 `--max-steps` 后停在结果画面。
3. 点击 `Reset` 可随时回到初始场景，再摆放并测试。按 `Esc` 或关闭窗口退出。

左侧面板显示 `shoulder_pan`、`shoulder_lift`、`elbow_flex` 和 `wrist_flex` 四个关节的目标角度。窗口放大时，图框、标题、刻度和图例也随之放大。蓝色实线 `Policy (deg)` 显示反归一化后的策略目标角度，橙色虚线 `Filtered (deg)` 显示滤波后、执行器限位裁剪前的角度。点击 `Start` 后记录最近 300 个控制步，回合结束后可继续查看，点击 `Reset` 清空。窗口缩小时会隐藏曲线面板，放大后可继续查看已记录的曲线。默认 `--joint-filter-alpha 1.0` 时两条曲线重合。

虚线框只出现在交互测试的主视图，录制示范、策略相机画面和批量评估录像均无边框。交互模式不录制视频，也不写批量评估报告。

### 评估时平滑关节目标

`--joint-filter-alpha` 控制一阶低通滤波。策略动作反归一化后，前五个关节角按「当前目标 × alpha + 上一步实际下发的目标 × (1 − alpha)」计算，再交给 MuJoCo。每回合首帧直接使用当前目标，夹爪开合指令始终直接下发。默认 `1.0` 关闭滤波。系数越小，目标变化越平缓，机械臂跟随新目标也越慢。`summary.json` 会记录本次使用的 `joint_filter_alpha`。

```bash
# 用同一批评估种子测试双相机策略，从 0.35 开始比较录像和成功率
MUJOCO_GL=egl python -m ACT.evaluate \
  --checkpoint ACT/outputs/so101_act_v2_dual/checkpoints/last/pretrained_model \
  --output ACT/outputs/eval_so101_act_v2_dual_filter035 \
  --episodes 20 --seed-start 10000 --joint-filter-alpha 0.35 --video
```

### 默认时序集成

批量评估和交互测试默认开启 ACT 时序集成。模型每个控制步都根据最新图像和关节状态预测 30 步，再把当前和之前的预测中指向同一控制时刻的六维目标加权平均。可同时使用 `--joint-filter-alpha` 平滑前五个关节的目标。

| 运行参数 | 执行方式 | 批量报告中的配置 |
| --- | --- | --- |
| 默认 | 每步重新预测并融合，优先使用检查点保存的系数，未设置时用 `0.01` | `n_action_steps` 为 `1`，`temporal_ensemble_coeff` 为实际系数 |
| `--temporal-ensemble-coeff 0` | 每步重新预测，对有重叠的预测等权平均。也可传其他非负系数 | `n_action_steps` 为 `1`，`temporal_ensemble_coeff` 为传入值 |
| `--no-temporal-ensemble` | 关闭集成，按检查点保存的动作队列长度执行。训练模板保存的是 `8` | `n_action_steps` 为检查点原值，`temporal_ensemble_coeff` 为 `null` |

两个时序集成参数互斥，只在评估或交互测试启动时生效。复测旧版未开启集成的结果时，加 `--no-temporal-ensemble`，并核对当时的摆位范围和种子。每次批量评估使用新的 `--output` 目录。

```bash
# 在关节滤波系数固定为 0.95 时，评估时序集成系数为 0.01 的抓放效果
MUJOCO_GL=egl python -m ACT.evaluate \
  --checkpoint ACT/outputs/so101_act_v2_dual/checkpoints/100000/pretrained_model \
  --output ACT/outputs/eval_so101_act_v2_dual_te001_filter095 \
  --episodes 20 --seed-start 10000 --joint-filter-alpha 0.95 \
  --temporal-ensemble-coeff 0.01 --video
```

## 复用到后续策略

ACT 和 Diffusion Policy 默认读取 `datasets/so101_pick_place_v2_dual` 下的同一份 LeRobotDataset。使用 LeRobot 版 π₀ 时，先根据模型配置确认相机键、任务文本和动作维度。使用 OpenVLA 的 RLDS 训练入口时，从原始数据导出目标格式，并核对其动作约定。当前示范存的是关节绝对目标，适配末端增量动作时需要结合 SO-101 运动学转换。

后续项目可以调用同一个 `sim/so101/` 环境并使用相同的评估种子。即便使用不同的 Python 环境，执行 `source env.sh` 后也能复用已缓存的模型资产和下载权重。

## 常见故障

| 现象 | 检查 |
| --- | --- |
| 找不到 SO-101 模型 | 确认已 `source env.sh` 并运行过 `python -m sim.so101 assets`。 |
| 找不到手柄或摇杆无反应 | 先用 `gamepads` 和 `calibrate --check-gamepad` 确认设备、轴和按键码。如果指定了肩键使能，测试时按住该键。 |
| 提示手柄事件队列溢出 | 读取线程在渲染和保存回合期间也会持续处理手柄事件。若内核仍报告溢出，程序会暂停手柄输入并重新同步。录制中会重置未完成的示范，已保存的回合可以继续使用。 |
| 右摇杆上推时无法抬升 | 在 `calibrate --check-gamepad` 中确认上推时第三项 Z 为正值。若始终为零，检查纵轴事件码，并在遥操作和录制时传入同一组 `--axes`。 |
| GLFW 或 EGL 初始化失败 | 交互步骤在桌面会话中运行。无窗口评估可从命令前指定 `MUJOCO_GL=egl`，并检查系统 EGL 驱动。 |
| 录了回合但未保存 | 查看终端是否出现成功提示。积木须抬起且释放后稳定落在托盘内，超时或手动复位的尝试会丢弃。 |
| 数据读取失败 | 先确认录制已正常结束，用 `inspect` 测试本地数据和视频解码。训练配置指定了 PyAV。 |
| 检查点缺少归一化统计量 | 评估会在加载时报告缺失的字段。核对 `--checkpoint` 是否指向完整的 `pretrained_model/`，并从同一检查点恢复预处理、后处理 JSON 及各自引用的统计量文件。 |
| CUDA 不可用或显存不足 | 使用 `nvidia-smi` 和 PyTorch 检查驱动与安装，或将 batch size 降到 1，用短训练重测。 |

[LeRobot 0.4.4 源码](https://github.com/huggingface/lerobot/tree/v0.4.4) · [SO-101 模型来源](https://huggingface.co/lerobot/so101-tabletop-mujoco/tree/4684f500b94d07194f2c860314c4e27cb9349e8c/robotstudio_so101) · [ACT 文档](https://huggingface.co/docs/lerobot/act)
