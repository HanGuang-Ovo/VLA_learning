# SO-101 双相机 Diffusion Policy 工程概览

当夹爪接近红色积木时，固定相机能看到积木相对托盘的位置，腕部相机能看到夹爪与积木的间距，关节状态描述机械臂当前的姿态。这个工程让策略根据最近两帧这样的观测，从随机噪声逐步生成一段六维关节目标，再把其中 8 步交给 MuJoCo 执行。安装、采集、短训、续训和评估的完整命令见[实验指南](README.md)。

## 从手柄示范到闭环抓放

```mermaid
flowchart TD
    Pad["手柄操作"] --> IK["逆运动学算出关节目标"]
    IK --> Record["记录动作前的双相机、实测关节状态和本步下发的目标"]
    Record -->|抓放成功后保存回合| Data[("LeRobot 双相机示范")]
    Data --> Train["给示范动作加噪，训练网络预测噪声"]
    Train --> Ckpt["保存权重、配置和输入输出统计量"]
    Ckpt --> Plan["动作队列为空时，生成一段动作"]
    Sim["MuJoCo 读取双相机与关节状态"] --> Hist["更新最近两帧观测"]
    Hist -->|队列为空| Plan
    Plan --> Queue["从队列取一个六维目标"]
    Hist -->|队列有剩余| Queue
    Queue --> Step["还原物理单位，执行一个控制步"]
    Step -->|回合继续| Sim
    Step -->|成功或超时| Report["逐回合结果、成功率和可选录像"]
```

### 1. 一帧示范记录了什么

录制端先在同一仿真时刻读取两张 RGB 图和关节状态，再执行手柄控制器给出的目标，把经过执行器限位裁剪的目标写入同一帧。比如夹爪收到闭合指令、指尖刚碰到积木时，`observation.state` 中的开度与 `action` 中的开度可以不同。前者描述实际位置，后者描述发给执行器的指令。[采集时序](../sim/so101/dataset.py) · [关节接口与任务判定](../sim/so101/env.py)

| 数据键 | 一帧的含义 |
| --- | --- |
| `observation.images.front`、`observation.images.wrist` | 同步的固定与腕部 RGB 图，采集分辨率为高 240、宽 320 |
| `observation.state` | 五个实测关节角（度）和夹爪开度（百分比） |
| `action` | 同样顺序的六维绝对位置目标，依次为肩部水平转动、肩部抬升、肘部屈伸、腕部屈伸、腕部滚转、夹爪 |
| `sim.seed` | 使用采集时的场景和采样范围重建积木初始摆位，供回放使用 |

训练模板默认使用 v2 数据集，包含 **50 条成功示范、12,391 帧**。已采集的 v3 数据集有 **75 条成功示范、18,043 帧**。两份数据均以 30 Hz 采集，使用 v3 时可在训练命令中同时指定数据目录、仓库 ID 和新的输出目录。[v2 元信息](../datasets/so101_pick_place_v2_dual/meta/info.json) · [v3 元信息](../datasets/so101_pick_place_v3_dual/meta/info.json) · [训练命令](README.md#训练)

每个控制步推进 8 个物理子步。采集和评估都要求积木中心曾到达 5.5 cm 高度，随后完整进入托盘，底面接近盘底，线速度足够低，夹爪张开且末端离开。放稳条件连续满足 12 个控制步才记为成功。[场景](../sim/so101/scene.xml) · [环境实现](../sim/so101/env.py)

### 2. 跟踪示范的第 100 帧

假设把同一回合的第 100 帧作为当前时刻，且前后都有足够帧。观测偏移是 `[-1, 0]`，动作偏移是 `[-1, 0, …, 14]`。动作窗口和观测窗口从同一帧起算，所以第一个动作属于过去。[策略采样偏移](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/diffusion/configuration_diffusion.py)

| 在这个例子中 | 对应的帧 | 用途 |
| --- | --- | --- |
| 观测历史 | 99、100 | 两个时刻的双相机与关节状态一起作为条件 |
| 完整动作轨迹 | 99 到 114，共 16 项 | 训练时用整段示范构造去噪目标 |
| 本次执行片段 | 100 到 107，共 8 项 | 推理时取预测张量的 `[:, 1:9]`，依次执行 |
| 下一次规划 | 观测 107、108 | 第 108 步读到新的实际状态后，重新生成轨迹 |

在回合首帧取样时，数据加载器复制首帧填补缺少的历史，同时把过去那一项动作标为 `action_is_pad=True`。回合末端越界的动作同样复制边界帧并标记。训练的 `drop_n_last_frames=7` 将每回合末尾 7 帧剔出**采样起点**，这些帧仍能作为较早窗口中的动作标签。因此，默认 v2 数据集有 `12,391 − 50 × 7 = 12,041` 个候选起点。即使最后一个候选起点仍有部分未来动作越界，掩码也会将这些位置的损失置零。[训练模板](configs/train.json) · [回合采样器](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/datasets/sampler.py) · [窗口索引与填充](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/datasets/lerobot_dataset.py)

### 3. 模型怎样从示范中学到动作

训练中的两条数据路径在一维 U-Net 汇合。一条把场景和机械臂状态编码成条件向量，另一条从示范构造一段带噪动作。这里的“一维”指卷积沿 **16 个动作时刻**滑动。图像的二维空间结构已经由视觉编码器处理。[模型实现](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/diffusion/modeling_diffusion.py) · [Diffusion Policy 论文项目页](https://diffusion-policy.cs.columbia.edu/)

| 输入或中间量 | 默认形状，`B` 为批大小，正式模板取 6 | 怎样得到 |
| --- | --- | --- |
| 每一路图像 | `[B, 2, 3, 240, 320]` | 解码为浮点 RGB，按 ImageNet 均值和标准差归一化，在编码器内缩放到 `120 × 160` |
| 每个时刻的视觉特征 | `[B, 2, 128]`（中间轴是时间） | 两路图像共享 ResNet-18。每路的空间 softmax 提取 32 个二维关键点，再经线性层和激活得到 64 维特征 |
| 状态与全局条件 | `[B, 2, 6] → [B, 268]`（拼入视觉特征后） | 状态按各维训练最小值、最大值归一化。每个时刻拼接 `6 + 64 + 64 = 134` 维，两帧依时间顺序展开 |
| 动作、噪声和预测噪声 | 各为 `[B, 16, 6]` | 动作按各维最小值、最大值映射到归一化空间，噪声在相同形状上采样 |
| 动作填充掩码 | `[B, 16]` | 每个位置标记该动作是否越过本回合边界 |

一次训练更新可以沿 `DiffusionPolicy.forward() → DiffusionModel.compute_loss()` 阅读。

1. 为每条示范动作轨迹随机抽一个噪声等级 `k`，取值为 0 到 99，再采样一段标准高斯噪声 `ε`。调度器按该等级的信号和噪声权重混合两者，得到带噪轨迹。100 表示可选噪声等级数，每条样本在本次更新只抽一个等级。
2. U-Net 读取带噪轨迹、等级 `k` 和 268 维观测条件。默认三层通道宽度为 128、256、512。条件作用在残差块中，使网络能针对当前画面和关节姿态预测这次加入的 `ε`。
3. 训练器计算预测噪声与实际噪声的逐元素平方误差，将填充位置乘零，然后对整个张量求均值并反向传播。默认使用 Adam 和带预热的余弦学习率调度。训练日志的 `loss` 衡量噪声预测误差，闭环抓放成功率由仿真另外测量。[去噪网络与损失](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/diffusion/modeling_diffusion.py) · [训练循环](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/scripts/lerobot_train.py)

### 4. 部署时怎样从噪声走到一个控制步

每回合先重置策略队列，用首帧补齐两帧历史。队列为空时，模型编码一次观测，再随机生成一段 `[1, 16, 6]` 的初始噪声。DDIM 调度器默认调用 U-Net **10 次**，每次根据预测噪声更新整段轨迹。在这 10 次迭代期间，MuJoCo 等待同一次规划完成。最后从当前时刻起保留 8 个目标。[策略入口](evaluate.py) · [动作生成与队列](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/diffusion/modeling_diffusion.py)

每个控制步，`run_episode()` 仍会读取最新画面与状态，更新观测历史，从队列取一个动作。后处理器用检查点里的统计量还原关节角与夹爪百分比。若开启关节滤波，前五维再与上一步限位后下发的目标加权，夹爪直接使用当前目标。仿真执行后立即检查成功条件。按默认配置，从控制步 0 开始跑 17 步会在步 0、8、16 规划三次。[闭环执行](../sim/so101/evaluation.py)

| 想观察的变化 | 相关设置 | 在本工程中的含义 |
| --- | --- | --- |
| 缩短两次重新规划的间隔 | `--n-action-steps` | 默认 8 步对应约 0.267 秒仿真时间。改为 1 后，每个控制步都根据最新历史重新规划。上限为 `16 − 2 + 1 = 15` |
| 融合连续两次规划 | `--overlap-ensemble` | 默认关闭。每次规划额外保留最多一个执行片段，遇到预测窗口末端时按实际重叠长度融合。重叠时间步的前五个关节取新旧目标的等权平均，夹爪取新目标。开启时须至少留出一步重叠 |
| 改变每次规划的计算量 | `--num-inference-steps` | 控制每次生成完整轨迹要执行多少次去噪。默认 10，当前训练模板允许 1 到 100 |
| 复现批量结果 | `--seed-start`、`--policy-seed` | 前者决定各回合的积木摆位，后者在启动时设置一次，控制扩散采样随机流。复测时保持检查点、设备、种子顺序和采样配置一致 |

默认批量评估使用摆位种子 `10000–10019`，每回合最多 900 步。先看 `success` 和 `steps`，再看 `lifted`。若 `lifted=true` 而 `success=false`，积木已达到抬升阈值，可用录像区分搬运途中掉落、未放入托盘或释放后未稳定。`--interactive` 支持点选桌面摆位、Start/Reset，并显示前四个关节目标的滤波前后曲线。图框和文字随窗口放大。用 **Show Range** 可在主视图查看当前 **12 × 12 cm** 的种子采样区，用 **Hide Range** 收起。边框默认隐藏，录制数据和批量评估录像均无边框。[评估命令](README.md#仿真评估) · [摆位参数](../sim/so101/env.py) · [窗口实现](../sim/so101/viewer.py)

## 工程文件与训练产物

| 阅读入口 | 负责的环节 |
| --- | --- |
| [仿真命令](../sim/so101/__main__.py)、[控制器](../sim/so101/control.py)、[数据写入](../sim/so101/dataset.py) | `record` 组织遥操作，`CartesianController.action()` 求关节目标，`add_step()` 对齐观测与动作。`inspect` 可查字段，`replay` 可按种子回放 |
| [训练模板](configs/train.json)、[依赖版本](requirements.txt) | `lerobot-train` 读取此配置并调用 LeRobot 0.4.4。模板默认训练 100,000 次更新，每 5,000 步保存一次 |
| [扩散评估入口](evaluate.py) | `load_policy()` 核对策略类型及推理参数，`main()` 设置采样种子并启动评估 |
| [共用评估](../sim/so101/evaluation.py)、[仿真环境](../sim/so101/env.py) | `restore_policy()` 恢复模型与处理器并检查必需统计量，`run_episode()` 负责观测到动作的循环，`PickPlace.step()` 推进物理并判断成功 |

训练的默认根目录为 `Diffusion_Policy/outputs/so101_diffusion_v2_dual/`。以下路径相对于一次训练或评估的输出目录。

| 产物 | 学习或排查时看什么 |
| --- | --- |
| `checkpoints/<步数>/pretrained_model/config.json`、`model.safetensors` | 这次训练实际使用的输入、动作窗口、网络配置和权重。评估时将整个 `pretrained_model/` 传给 `--checkpoint` |
| `pretrained_model/policy_preprocessor.json`、`policy_postprocessor.json` 和各自引用的 `*.safetensors` | JSON 描述处理步骤，`state_file` 引用的文件保存统计量。以 v2 为例，按最小值和最大值反归一化时，模型输出的夹爪目标 `0` 对应约 30% 的实际开度 |
| `pretrained_model/train_config.json` 与同一检查点下的 `training_state/` | 续训从保存的训练配置启动，并恢复累计步数、优化器、学习率调度器和随机数状态。`checkpoints/last` 指向最近一次保存 |
| 评估目录的 `summary.json`、`seed_*.mp4` | 报告记录本次使用的检查点、去噪步数、执行片段长度及逐回合结果。开启录像后，每个回合保存执行前的固定相机画面，并补一帧终态 |

旧加载流程中，若处理器 JSON 丢失 `state_file` 引用，LeRobot 可能载入了模型却跳过相应缩放。例如，夹爪的归一化目标 `0` 会被仿真直接读成 0% 开度。现在共用加载器会在运行回合前检查处理器所需的统计量，并在缺失时指出字段。传入 `last/pretrained_model` 时，评估启动时固定实际步数目录，这次加载和报告都使用该路径，即使训练随后更新了 `last`。[加载与报告代码](../sim/so101/evaluation.py) · [回归测试](test_evaluation.py)

## 对照 ACT 的阅读顺序

先用第 100 帧的例子画出两个策略各自的动作窗口，再跟踪第一个实际下发的动作。ACT 用当前一帧观测预测从当前起的 30 步，批量评估和交互测试默认每步重新预测，并融合各动作块对当前步的预测。加 `--no-temporal-ensemble` 可用检查点保存的动作队列，本地 v2 检查点的队列长度是 8。Diffusion Policy 用最近两帧预测从前一帧起的 16 步，默认依次执行第 2 至第 9 项，队列用完后再规划。把 `--n-action-steps` 设为 `1` 时，每个控制步取当次规划的当前目标。ACT 解码器直接给出目标序列，扩散策略反复调用去噪网络后截取执行片段。[ACT 工程概览](../ACT/PROJECT_OVERVIEW.md) · [ACT 默认时序集成](../ACT/README.md#默认时序集成)

读代码时，沿 `add_step() → observation_delta_indices / action_delta_indices → compute_loss()` 可以还原一个训练样本。再沿 `run_episode() → select_action() → generate_actions() → PickPlace.step()` 走一遍，重点看队列何时变空、采样循环何时结束，以及关节角在哪一步恢复成度。按[实验指南](README.md)完成两步 CPU 短训和一个带录像的回合，即可用自己的检查点对照这两条路径。
