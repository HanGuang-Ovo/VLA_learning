# SO-101 双相机 Diffusion Policy 抓放实验

SO-101 从桌面夹起红色积木，把它放到固定的绿色托盘里，松开夹爪并等待积木稳定。实验复用 ACT 的 MuJoCo 场景、抓放成功判定和双相机示范。输入是固定相机、腕部相机的 RGB 图像与六维关节状态，输出是五个关节的绝对角度（度）和夹爪开合（0–100%）。控制频率为 30 Hz。

训练调用 LeRobot 0.4.4 的 Diffusion Policy。默认用共享的 ResNet-18 编码两路缩放到 120 × 160（高 × 宽）的图像，使用条件一维 U-Net 学习去噪。每次用最近 2 帧观测生成一段 16 步动作序列，其中第 1 项对应上一帧。仿真从当前帧对应的第 2 项开始执行 8 步，约 267 毫秒，随后重新规划。默认每次规划运行 10 步 DDIM 去噪。 [Diffusion Policy 论文与项目页](https://diffusion-policy.cs.columbia.edu/)

## 环境与数据

想跟着一个样本读代码，可先看第 100 帧怎样变成训练窗口，以及推理时取哪 8 步动作。[工程概览](PROJECT_OVERVIEW.md)

以下命令均在 `VLA_learning/` 根目录执行。已有 ACT 使用的 Python 3.11 `vla` Conda 环境时，可以直接复用。

```bash
conda activate vla
source env.sh
python -m pip install -r Diffusion_Policy/requirements.txt
python -m sim.so101 assets
```

首次安装 CUDA 版 PyTorch 或配置手柄时，可参照 ACT 的环境与采集说明。 [ACT 实验指南](../ACT/README.md)

训练配置默认读取工作区根目录的 `datasets/so101_pick_place_v2_dual`，与 ACT 共用已有的 50 条双相机示范。已采集的 `datasets/so101_pick_place_v3_dual` 有 75 条示范、18,043 帧，可用 `inspect` 检查两路相机、状态和动作字段。两种策略的录制入口都是 `python -m sim.so101 record`，如需另录一版，使用 `datasets/` 下尚不存在的目录。[采集和摆位说明](../ACT/README.md#3-采集示范并检查数据)

```bash
python -m sim.so101 inspect --root datasets/so101_pick_place_v3_dual
```

## 训练

先用真实示范验证数据加载、反向传播和检查点写入。下面的短训命令可在无 CUDA 的机器上运行。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 lerobot-train --config_path=Diffusion_Policy/configs/train.json \
  --policy.device=cpu --batch_size=2 --num_workers=0 \
  --steps=2 --log_freq=1 --save_freq=2 --output_dir=Diffusion_Policy/outputs/smoke
```

正式训练默认使用 CUDA、批大小 6、训练 100,000 步，每 5,000 步保存检查点。显存吃紧时可加 `--batch_size=2`。训练输出目录需为新目录，续训则使用既有检查点里的 `train_config.json`。`--steps` 指累计训练步数。

```bash
# 使用模板默认的 v2 数据训练
lerobot-train --config_path=Diffusion_Policy/configs/train.json
```

使用已采集的 v3 示范时，同时指定数据目录、仓库 ID 和新的输出目录。对照 ACT 时，两种策略使用同一份示范。[ACT 训练命令](../ACT/README.md#4-训练-act)

```bash
lerobot-train --config_path=Diffusion_Policy/configs/train.json \
  --dataset.root=datasets/so101_pick_place_v3_dual \
  --dataset.repo_id=local/so101_pick_place_v3_dual \
  --output_dir=Diffusion_Policy/outputs/so101_diffusion_v3_dual
```

```bash
# 从 v3 最近的检查点恢复，训练至累计 120,000 步
lerobot-train \
  --config_path=Diffusion_Policy/outputs/so101_diffusion_v3_dual/checkpoints/last/pretrained_model/train_config.json \
  --resume=true --steps=120000
```

## 仿真评估

`--checkpoint` 接受整个 `pretrained_model/` 目录。评估会加载训练时保存的输入归一化和动作反归一化统计量，缺少必需统计量会在加载时报错。遇到缺失时，从同一检查点恢复预处理、后处理 JSON 及各自引用的统计量文件。若传入 `checkpoints/last/pretrained_model`，评估启动时会解析并固定实际的步数目录，报告也记录这个目录。先用短训检查点验证推理、动作执行和录像写入。[共用加载代码](../sim/so101/evaluation.py)

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m Diffusion_Policy.evaluate \
  --device cpu --checkpoint Diffusion_Policy/outputs/smoke/checkpoints/last/pretrained_model \
  --output Diffusion_Policy/outputs/eval_smoke --episodes 1 --max-steps 30 --video
```

正式比较时，使用与 ACT 相同的 20 个留出种子 `10000–10019`、900 步上限和滤波设置。`summary.json` 包含抓放成功率、逐回合抬升状态、步数、积木最终坐标及实际推理配置。`--video` 会额外保存每个种子的固定视角 MP4。`--policy-seed` 默认 42，批量复测时使用相同的种子顺序、设备和采样设置。

```bash
MUJOCO_GL=egl python -m Diffusion_Policy.evaluate \
  --checkpoint Diffusion_Policy/outputs/so101_diffusion_v3_dual/checkpoints/last/pretrained_model \
  --output Diffusion_Policy/outputs/eval_so101_diffusion_v3_dual \
  --episodes 20 --seed-start 10000 --video
```

Diffusion Policy 在批量评估和交互测试中使用动作队列，队列用完后重新规划。可以用 `--num-inference-steps` 调整每次采样的去噪步数，或用 `--n-action-steps` 调整重新规划的间隔。设为 `1` 时，每一步使用当次生成的当前目标。ACT 的时序集成设置见 [ACT 评估指南](../ACT/README.md#默认时序集成)。`--joint-filter-alpha` 默认 1.0，调低后会平滑五个关节角的目标，夹爪目标直接执行。

在 Linux 桌面中，可打开 MuJoCo 窗口，点 **Show Range** 在主视图显示积木中心的种子摆放范围，点 **Hide Range** 隐藏白色虚线框。虚线框默认隐藏，录制示范、策略相机画面和批量评估录像均无边框。左键点击框内或框外的桌面摆放积木，再点 **Start** 执行。点 **Reset** 复位，按 **Esc** 退出。无 CUDA 时加 `--device cpu`。

交互和批量评估均可加 `--overlap-ensemble`（默认关闭）。下面的设置每 4 步重新规划一次，每次保留从当前起的 8 步。第一段直接使用新预测，从第二段起，对同一时刻的前五个关节目标取新旧预测的平均值，夹爪采用新预测。随后 `--joint-filter-alpha 0.25` 对关节目标做低通滤波。批量报告用 `overlap_ensemble`、`n_action_steps` 和 `joint_filter_alpha` 记录这三项设置。

```bash
MUJOCO_GL=glfw python -m Diffusion_Policy.evaluate --interactive \
  --checkpoint Diffusion_Policy/outputs/so101_diffusion_v3_dual/checkpoints/last/pretrained_model \
  --joint-filter-alpha 0.25 --n-action-steps 4 --overlap-ensemble
```

训练配置和策略评估入口位于 `Diffusion_Policy/`，闭环、录像、报告和摆位窗口流程由 `sim/so101/evaluation.py` 统一实现。 [训练配置](configs/train.json) · [共用评估](../sim/so101/evaluation.py)
