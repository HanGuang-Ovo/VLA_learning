# SO-101 双相机 ACT 工程概览

本工程在 MuJoCo 中复现 SO-101 抓放任务。先用手柄示范如何把积木放进固定托盘，再用 LeRobot 训练 ACT，最后在同一个环境中测试策略能否独立完成任务。人的示范与策略推理共用关节目标格式、物理仿真和成功判定。各阶段的运行命令见 [ACT 操作指南](README.md)。

## 总体流程

从上往下读，**示范数据集**和 **ACT 检查点**分别是采集交给训练、训练交给评估的产物。评估框中的回箭头表示同一个回合内的反馈。

```mermaid
flowchart TB
    subgraph Capture["准备与采集"]
        direction LR
        Calibrate["1. 场景与手柄校准<br/>核对初始状态、相机和手柄"]
        Record["2. 遥操作录制<br/>手柄 → 逆运动学 → 仿真"]
        Calibrate --> Record
    end

    Data[("LeRobot 示范数据集<br/>双路图像 · 状态 · 动作 · 种子")]
    Train["3. 离线训练<br/>从示范学习预测动作序列"]
    Checkpoint[["ACT 检查点<br/>模型权重 · 归一化参数"]]

    subgraph Eval["4. 闭环评估 · 种子摆位或手动摆位"]
        direction LR
        Observe["读取相机图像<br/>和关节状态"]
        Predict["ACT 每步预测动作块<br/>融合对当前步的预测"]
        Execute["MuJoCo 执行动作<br/>更新状态并判断成功"]
        Observe --> Predict --> Execute
        Execute -->|回合继续| Observe
    end

    Report["批量报告与可选录像<br/>逐回合抬升标志 · 抓放成功率"]

    Capture -->|保存成功回合| Data
    Data --> Train --> Checkpoint --> Eval
    Eval -->|批量模式| Report
    Eval -->|交互模式| Live["实时观察抓放与四个关节的目标曲线"]

    classDef process fill:#edf3fc,stroke:#5d7fa9,color:#172f4e
    classDef artifact fill:#eaf6ee,stroke:#5b8c72,color:#18392c
    class Calibrate,Record,Train,Observe,Predict,Execute process
    class Data,Checkpoint,Report artifact
    style Capture fill:#f7f9fc,stroke:#a8b9ce,color:#172f4e
    style Eval fill:#f7f9fc,stroke:#a8b9ce,color:#172f4e
```

1. **校准时先建立可重复的起点。** `calibrate` 用指定种子重置场景，检查 SO-101 的初始关节、控制范围、相机画面和手柄映射。确认摇杆方向和按键动作后，再进入 `teleop` 练习抓取、搬运和放置。[校准与遥操作入口](../sim/so101/__main__.py)
2. **录制时把人的操作变成训练样本。** `record` 用逆运动学把手柄速度转换成关节目标。在第 `t` 个控制步，先采集 `front`、`wrist` 两路图像和实测关节状态，再执行关节目标。程序把本次观测和实际下发的目标一起写成一帧。积木放稳后才提交整条示范，`inspect` 可以查看字段和首帧，`replay` 可以复查原动作能否重现抓放。[逆运动学](../sim/so101/control.py) · [采集时序](../sim/so101/dataset.py)
3. **训练时从磁盘里的示范取样。** `lerobot-train` 读取某个时刻的双路图像和关节状态，从同一时刻开始取最多 30 步动作作为模仿目标。每次保存的检查点记录模型和它所用的归一化参数，供评估按训练时的格式处理观测和还原动作。[训练配置](configs/train.json) · [训练命令](README.md#4-训练-act)
4. **评估时让策略控制一个新回合。** `ACT.evaluate` 用留出的种子重新摆放积木，并清空上一回合的预测。ACT 默认每个控制步都根据当前观测预测 30 步动作，把不同动作块中指向当前时刻的预测加权融合。MuJoCo 执行融合后的目标并更新状态，直到成功或达到步数上限。[评估循环](../sim/so101/evaluation.py)

采集和评估共用 `PickPlace.step()`。采集时由手柄产生动作，评估时由模型产生动作。两者使用同一个物理引擎、六维动作格式和抓放成功判定，这使得示范回放与策略结果可以在同一场景下解释。[环境实现](../sim/so101/env.py)

## 1. 搭建场景并校准控制

`scene.xml` 定义桌面、积木、固定托盘和外部相机 `front`。腕部相机 `wrist_cam` 随 SO-101 模型加载。每回合通过种子选择积木在九宫格中的单元和格内位置。`CUBE_SPAWN_HALF_RANGE = [0.060, 0.060]` 表示 X、Y 两轴各向中心两侧延伸 6 cm，对应 12 × 12 cm 的当前采样区。相同场景和摆位范围下，同一个种子可以重建同一个起点。`calibrate` 用于检查初始关节状态、动作范围、相机和手柄映射。[场景定义](../sim/so101/scene.xml) · [复位与观测](../sim/so101/env.py) · [仿真命令入口](../sim/so101/__main__.py)

手柄后台线程读取摇杆和按键。`CartesianController.action()` 把摇杆转成世界坐标系的 XYZ 速度，再按 30 Hz 计算当前控制步的末端位移。`solve_step()` 用雅可比和阻尼最小二乘求解前四个关节的位置目标，并尽量让夹爪朝下。腕部滚转保持原目标，夹爪开合由按键控制。[手柄输入](../gamepad.py) · [逆运动学](../sim/so101/control.py)

仿真每个 **30 Hz 控制步**包含 **8 个 240 Hz 的物理子步**。成功判定要求积木曾被抬升，随后完整落入托盘、夹爪张开且末端离开，积木连续稳定约 0.4 秒。MuJoCo 窗口可自由观察场景，右下角实时显示固定和腕部相机。[动力学与任务判定](../sim/so101/env.py) · [双相机预览](../sim/so101/viewer.py)

例如把摇杆向前推一个控制步，程序先用速度乘以 1/30 秒得到期望位移，再用当前位置的雅可比矩阵近似“关节转动多少能产生这段位移”。求解器同时考虑夹爪朝向、关节行程和单步最大转角，尝试缩小更新步幅以降低末端误差。求出的目标交给位置执行器，机械臂经过动力学和接触求解才到达下一状态。因此，积木挡住夹爪时，同一帧里的关节目标和下一帧的实测关节角可以不同。[控制器](../sim/so101/control.py) · [执行器接口](../sim/so101/env.py)

积木中心到过 5.5 cm 高度就置位 `lifted`。随后环境按积木的实际朝向计算包围盒，检查它是否完整进入托盘、底面是否接近盘底，再检查积木速度、夹爪开度和末端距离。连续 12 个控制步满足放稳条件才置位 `success`。这一判定既决定示范能否保存，也决定策略回合何时成功结束。[成功判定](../sim/so101/env.py)

## 2. 录制示范并验证数据

每一帧先读取时刻 `t` 的两张图像和关节状态，再下发从 `t` 到 `t+1` 的关节目标。这样，模型能学习给定当前观测时人下一步会怎么操作。状态是实测位置，动作是执行器的绝对位置目标。两者采用同一套六维顺序，前五项为关节角度，最后一项为夹爪开合百分比。[采集时序](../sim/so101/dataset.py)

| 数据键 | 含义 |
| --- | --- |
| `observation.images.front` | 固定相机 RGB，320×240、30 Hz |
| `observation.images.wrist` | 腕部相机 RGB，同分辨率和帧率 |
| `observation.state` | 当前五个关节角和夹爪开合 |
| `action` | 同一顺序的六维绝对位置目标 |
| `sim.seed` | 用于重建积木起点的回合种子 |

正式录制只提交成功回合。`inspect` 用于检查字段和相机首帧，`replay` 按种子重建场景，重新执行记录的动作。窗口预览直接绘制到屏幕，数据集图像由离屏渲染器同步采集。工作区根目录的 `datasets/so101_pick_place_v2_dual` 有 50 条双相机示范、12,391 帧，`datasets/so101_pick_place_v3_dual` 有 75 条双相机示范、18,043 帧，两份数据均可供 ACT 和 Diffusion Policy 使用。[录制与回放入口](../sim/so101/__main__.py)

## 3. 让 ACT 学习预测动作序列

`lerobot-train` 从某个示范时刻取两路 RGB 和六维关节状态，用从该时刻开始的最多 **30 个控制步**的示范动作作为目标。任务文本和种子随数据保存，供回放和后续策略适配使用。当前 ACT 的观测输入是图像和关节状态。[ACT 源码](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)

`ACT/configs/train.json` 是启动模板，默认读取双相机 v2 数据，新训练写入 `ACT/outputs/so101_act_v2_dual_retrain/`。使用 v3 时，通过 `--dataset.root` 和 `--dataset.repo_id` 选定数据，并指定新的 `--output_dir`。检查点里的 `train_config.json` 记录运行实际采用的批大小、总训练步数和其他参数。`pretrained_model/` 包含部署所需的模型与处理配置，`training_state/` 保存续训需要的优化器和步数等状态。`last` 指向最近一次保存的检查点。[训练模板](configs/train.json) · [训练与续训用法](README.md#4-训练-act)

### 一帧如何变成一个训练样本

设某条示范的第 100 帧拍到夹爪正靠近积木。数据加载器取这一帧的两张图像与实测关节状态作为条件，再从同一示范取第 100 至 129 帧的动作作为标签。换到第 101 帧采样，标签窗口就向后移动一格。这样，同一段抓取动作可以从多个起点学习。若示范最后一帧是第 104 帧，从第 100 帧起只有五个真实动作。加载器把越界索引截到最后一帧，并用 `action_is_pad` 标记后 25 项，保持张量形状固定，同时守住回合边界。[ACT 的采样偏移](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/configuration_act.py) · [LeRobot 的回合索引与掩码](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/datasets/lerobot_dataset.py)

| 送入网络的数据 | 双相机正式训练的一批样本 | 每个轴的含义 |
| --- | --- | --- |
| 固定相机、腕部相机 | 每路 `[6, 3, 240, 320]` | 6 个采样起点，各取当前一张 RGB 图像 |
| 关节状态 | `[6, 6]` | 每个起点的 5 个关节角和 1 个夹爪开度 |
| 示范动作块 | `[6, 30, 6]` | 每个起点连续 30 步，每步 6 个绝对位置目标 |
| 填充掩码 | `[6, 30]` | 每个动作时刻一个布尔标记，True 表示越界填充 |

图像解码为通道在前的浮点 RGB。正式运行启用了 ImageNet 图像均值和标准差，关闭了随机图像增强。状态与动作则按示范数据各维的均值和标准差缩放，使关节角和夹爪开度能在统一的数值尺度上参与学习。训练后将处理器和统计量随权重保存，部署时按相同参数处理观测并反归一化动作。[数据集工厂](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/datasets/factory.py) · [实际训练配置](outputs/so101_act_v2_dual/checkpoints/100000/pretrained_model/train_config.json)

### 对照原论文图 4 阅读双相机 ACT

Zhao 等人在《Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware》的图 4 中，把 ACT 画成一个条件变分自编码器（CVAE）。读左半边时，问“已知人接下来做了什么，怎样概括这段动作的变化？”读右半边时，问“给定眼前场景、关节位置和这个概括，怎样生成动作？”右半边整个策略充当 CVAE 的解码器，它内部又包含 Transformer 编码器和解码器。原实验使用双臂与四台相机。下图沿用这两条计算路径，换成本工程的单臂、双相机和六维动作。网络尺寸取自第 100,000 步的检查点，训练日志记录了 51,561,350 个参数。[原论文图 4，PDF 第 4 页](https://arxiv.org/pdf/2304.13705#page=4) · [作者项目页的架构图](https://tonyzhaozh.github.io/aloha/) · [本地策略配置](outputs/so101_act_v2_dual/checkpoints/100000/pretrained_model/config.json)

```mermaid
flowchart TB
    Images["固定相机与腕部相机<br/>每路 3 × 240 × 320"] --> Vision["共享 ResNet-18<br/>每路得到 80 个图像 token"]
    State["当前六维关节状态"] --> StateToken["线性投影<br/>得到 1 个状态 token"]
    State --> CVAE["CVAE 编码器 · 4 层"]
    Demo["示范动作块与填充掩码"] --> CVAE
    CVAE --> Posterior["后验分布的均值与对数方差"]
    Posterior -->|训练时采样| Latent["32 维潜变量 z"]
    Prior["推理时取先验均值 0"] --> Latent
    Vision --> Encoder["主 Transformer 编码器<br/>4 层 · 融合 162 个 token"]
    StateToken --> Encoder
    Latent --> Encoder
    Encoder --> Decoder["Transformer 解码器<br/>1 层 · 30 个可学习查询"]
    Decoder --> Head["线性动作头<br/>输出 30 × 6 的动作块"]
    Head --> Recon["有效动作上的 L1 误差"]
    Demo --> Recon
    Posterior --> KL["相对标准正态先验的 KL"]
    KL --> Loss["训练损失 = L1 + 10 × KL"]
    Recon --> Loss

    classDef observation fill:#edf3fc,stroke:#5d7fa9,color:#172f4e
    classDef latent fill:#fff4df,stroke:#b28a43,color:#473315
    classDef model fill:#eaf6ee,stroke:#5b8c72,color:#18392c
    class Images,Vision,State,StateToken observation
    class Demo,CVAE,Posterior,Latent,Prior latent
    class Encoder,Decoder,Head model
```

| 模块 | 处理过程 | 每个样本的张量尺寸 |
| --- | --- | --- |
| 视觉主干 | 两路 RGB 分别通过同一个 ResNet-18，并加入二维位置编码保留空间信息。 | 每路 `3 × 240 × 320` → `512 × 8 × 10` → `80 × 512` |
| 关节状态与潜变量 | 两个线性层分别把六维状态和 32 维 `z` 投影到 Transformer 的隐藏空间。 | 各得到 `1 × 512` |
| 主编码器 | 将两路图像、状态和潜变量的 token 拼接，再用 4 层 Transformer 进行融合。隐藏维度为 512，使用 8 个注意力头，前馈层中间维度为 3200。 | `(80 + 80 + 1 + 1) × 512 = 162 × 512` |
| 解码器与动作头 | 30 个可学习查询对应 30 个未来时刻，通过一层解码器读取主编码器的输出，每个查询经线性层回归一个动作。 | `30 × 512` → `30 × 6` |

### 一个 batch 如何更新权重

1. **从示范估计潜变量。** 训练时把一个可学习的汇总标记 `[CLS]`、当前关节状态和 30 个动作投影成序列。CVAE 编码器在注意力中屏蔽填充的动作位置，从汇总标记的输出估计 32 维均值 μ 和对数方差 log σ²，再用 `z = μ + σ × ε` 采样，其中 ε 服从标准正态分布。比如，同样从夹爪上方接近积木，快一些或先停一下都可能出现在成功示范中。潜变量让网络在训练时有途径表达这类动作变化。[LeRobot ACT 前向计算](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)
2. **从当前观测预测整块动作。** 主编码器融合相机特征、状态和 z。解码器的第一个查询学习当前应下发的目标，第二个查询学习下一控制步的目标，依次到第 30 个。一次前向计算并行得到 30 组预测。推理时真实未来动作不可用，策略直接取先验均值 `z = 0`，仍能沿这条观测路径生成整块动作。[原论文图 4](https://arxiv.org/pdf/2304.13705#page=4) · [策略实现](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)
3. **计算两项损失。** 重建项逐元素计算预测动作和示范动作在归一化空间的绝对差。LeRobot 0.4.4 先将填充位置的误差置零，再对整个 `[B, 30, 6]` 张量取平均。因此上例最后 25 步贡献零误差，分母仍包含这些位置。KL 项衡量估计出的潜变量分布与标准正态分布的差异，沿 32 个潜在维度求和，再对批次取平均。优化目标为 **L1 + 10 × KL**。抓放成功标志在录制时筛选示范，训练梯度来自这里的动作误差和分布约束。[损失实现](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py)
4. **用梯度更新参数。** `lerobot-train` 打乱采样起点，预处理一个 batch，再由 `update_policy()` 调用策略、反向传播、裁剪梯度、执行 AdamW 更新并清空梯度。一次训练 step 是一次参数更新。MuJoCo 的控制步则代表仿真推进 1/30 秒，两种步数用于不同环节。[LeRobot 训练循环](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/scripts/lerobot_train.py)

| 配置来源 | 数据与批大小 | 更新与保存 |
| --- | --- | --- |
| 仓库启动模板 | 默认 v2 双相机，batch size 2 | 目标 20,000 步，每 5,000 步保存 |
| 本地双相机 `100000` 检查点 | v2 双相机，batch size 6 | 累计 100,000 步，每 100 步记日志，每 5,000 步保存 |

这次双相机训练采用 AdamW，学习率为 `1e-5`，权重衰减为 `1e-4`，梯度范数上限为 10，使用固定学习率。检查点里的 `pretrained_model/` 足以部署，继续训练还要读取同级 `training_state/` 中的优化器状态、随机数状态和累计步数。日志里的 loss 反映对示范的拟合，抓放成功率要让策略实际控制机械臂才能测得。[启动模板](configs/train.json) · [本次运行的完整配置](outputs/so101_act_v2_dual/checkpoints/100000/pretrained_model/train_config.json) · [累计步数](outputs/so101_act_v2_dual/checkpoints/100000/training_state/training_step.json)

## 4. 在同一仿真中评估闭环表现

`ACT/evaluate.py` 按检查点选择所需相机，使用训练时保存的归一化参数处理输入，再把模型输出还原为关节角和夹爪目标。批量评估和交互测试默认每个控制步都预测 **30 步动作**，通过时序集成算出当前要执行的一个目标，因此推理配置中的 `n_action_steps` 是 `1`。优先沿用检查点保存的系数，未设置时用 `0.01`。用 `--temporal-ensemble-coeff 0` 可等权融合，或用 `--no-temporal-ensemble` 恢复检查点保存的动作队列长度。本文引用的 v2 检查点保存了 8 步，关闭集成后约每 267 毫秒仿真时间重新规划。批量报告记录实际的 `n_action_steps` 和 `temporal_ensemble_coeff`。[ACT 评估入口](evaluate.py) · [评估循环](../sim/so101/evaluation.py)

评估使用未参与录制的种子，例如 `10000–10019`。`summary.json` 保存逐回合结果，`lifted` 表示是否达到抬升判定，`success` 表示是否完成抓放。固定视角录像可以帮助定位对准、夹取、搬运或落稳的问题。训练 loss 用来观察对示范动作的拟合过程，比较检查点时用同一组种子的抬升率和成功率。[评估用法](README.md#5-部署并评估) · [Loss 绘图脚本](plot_loss.py)

### 对照原论文图 5 理解执行时序

把每次模型预测想成表格的一行，把要执行动作的控制时刻当作列。按行看，是一次预测覆盖的动作块。沿同一列看，是在不同时刻对**同一个执行时刻**做出的多次预测。例如，执行第 2 步时，第 0 步预测的第 3 项、第 1 步预测的第 2 项和第 2 步预测的第 1 项都指向此刻。论文图 5 用这种重叠关系说明时序集成。[原论文图 5，PDF 第 4 页](https://arxiv.org/pdf/2304.13705#page=4)

| 当前配置 | 在第 2 个控制步会发生什么（从 0 计数） |
| --- | --- |
| `--no-temporal-ensemble` 动作队列 | 第 0 步预测了 30 项并缓存前 8 项。此刻弹出第 3 项，第 8 步再用新观测预测。 |
| 默认时序集成（本检查点采用系数 0.01） | 每一步都重新预测动作块，对上述指向第 2 步的三项做归一化指数加权，得到当前六维目标。LeRobot 以最早预测为索引 0，正系数赋予较早预测略高的权重。 |
| 再开启 `--joint-filter-alpha 0.95` | 将已反归一化的前五维目标按“95% 当前目标 + 5% 上一步限位后下发目标”平滑，夹爪沿用当前输出。首步直接使用策略目标。 |

时序集成发生在策略内部，关节滤波发生在动作还原成物理单位之后。环境最后把角度和开合百分比转换为执行器单位、裁剪限位并推进动力学。下一步看到的关节状态包含接触和机械臂跟随目标的效果。[策略队列与时序集成](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/policies/act/modeling_act.py) · [推理与滤波](evaluate.py) · [仿真执行](../sim/so101/env.py)

### 手动摆位时如何读窗口

`--interactive` 打开桌面窗口。**Show Range** 在主视图绘制当前种子采样区的白色虚线框，**Hide Range** 将其收起。窗口启动时隐藏边框，录制示范和批量评估录像均无边框。点击框内或框外的桌面可移动积木，点击 **Start** 清空策略缓存并从当前摆位开始执行。[交互评估入口](evaluate.py) · [窗口与范围绘制](../sim/so101/viewer.py)

交互窗口显示前四个关节的目标角度图。每张图把蓝色实线（策略目标）与橙色虚线（滤波后的目标）画在同一坐标轴上，滤波值取自限位裁剪之前。使用 0.95 的系数时，大部分权重在当前目标上，两线可能近乎重合。曲线保留最近 300 个控制步，小窗口会隐藏面板，放大后可查看已记录的曲线，图框和文字也会放大。成功或超时后保留终态，**Reset** 清空曲线并复位，可重新摆放积木。[窗口与曲线](../sim/so101/viewer.py)

## 工程文件各自负责什么

### 仿真、手柄与采集

| 文件 | 作用 | 阅读入口 |
| --- | --- | --- |
| [sim/so101/__main__.py](../sim/so101/__main__.py) | `python -m sim.so101` 的入口，解析 `assets`、`gamepads`、`calibrate`、`teleop`、`record`、`inspect` 和 `replay`。负责组织控制循环、重置回合、保存成功示范和处理退出。 | `main()` 分发命令，`manual()` 是遥操作与录制的共用循环。 |
| [gamepad.py](../gamepad.py) | 从 Linux 输入设备读取摇杆和按键。后台线程负责及时取走事件，控制线程消费归一化速度和按键按下事件。内核队列溢出后会重新同步手柄状态。 | `GamepadCommandSource.read()`，由 `manual()` 每帧调用。 |
| [sim/so101/control.py](../sim/so101/control.py) | 定义手柄轴和世界 XYZ 的映射、速度和死区。`CartesianController` 用末端速度求解关节位置目标，并处理姿态约束、步长和限位。 | `gamepad_source()` 配置输入，`action()` 调用 `solve_step()` 完成逆解。 |
| [sim/so101/scene.xml](../sim/so101/scene.xml) | 声明桌面、积木、托盘、固定相机、光源和物理步长。机械臂挂到 `so101_mount`，腕部相机随机械臂资产加载。 | 由 `PickPlace` 加载并与 SO-101 资产编译成一个模型。 |
| [sim/so101/env.py](../sim/so101/env.py) | 封装仿真任务，管理种子摆位、相机渲染、关节状态、动作单位换算、物理推进和成功判定。录制、回放和推理都使用此环境。 | `PickPlace.reset()`、`observation()` 和 `step()`。 |
| [sim/so101/dataset.py](../sim/so101/dataset.py) | 定义 LeRobot 数据字段、双相机视频编码和读写接口。录制时把图像、状态、绝对动作、任务文本与种子写到同一帧。 | `create_dataset()` 建库，`add_step()` 采集并推进一步，`open_dataset()` 供检查和回放使用。 |
| [sim/so101/viewer.py](../sim/so101/viewer.py) | 管理 GLFW 窗口、自由视角与双相机预览。`PlacementViewer` 处理桌面点选、Start/Reset、种子范围边框和关节曲线。 | `viewer_context()` 创建窗口，`Viewer.sync()` 刷新主画面和预览。 |

例如，调整固定相机的安装位置看 `scene.xml`，调整积木随机摆放范围看 `env.py`，调整手柄移动方向或速度看 `control.py`。追踪录制时图像和动作是否对齐，从 `dataset.py` 的 `add_step()` 进入。

### ACT 训练、推理与运行环境

| 文件 | 作用 |
| --- | --- |
| [ACT/configs/train.json](configs/train.json) | `lerobot-train` 的启动模板，设置数据路径、设备、`batch_size`、`steps`、动作块长度和检查点保存间隔。默认使用根目录 `datasets/` 下的双相机 v2 数据。 |
| [ACT/evaluate.py](evaluate.py) | 加载 ACT 检查点，为批量评估与交互测试配置默认时序集成并启动评估。 |
| [sim/so101/evaluation.py](../sim/so101/evaluation.py) | 固定检查点路径，按检查点选择相机、恢复输入输出处理器并检查必需统计量。批量和交互入口共用 `run_episode()` 完成观测、推理与执行。批量模式另写报告与可选录像。 |
| [ACT/plot_loss.py](plot_loss.py) | 读取一个或多个训练日志，恢复跨续训的累计步数，画出日志 loss 和移动平均。输入是训练日志，输出是图像文件。 |
| [ACT/requirements.txt](requirements.txt) | 固定 LeRobot、MuJoCo、PyTorch、TorchVision 和 Matplotlib 的版本，便于在 Conda `vla` 中复现环境。 |
| [env.sh](../env.sh) | 用 `source env.sh` 为当前终端设置缓存路径，把 Hugging Face、LeRobot、Torch 和 pip 的缓存集中到项目级 `.cache/`，供后续策略复用。 |
| [.vscode/settings.json](../.vscode/settings.json) | 为 VS Code 的 Python 扩展设置 Conda 作为默认环境与包管理器。 |
| [.gitignore](../.gitignore) | 告诉 Git 忽略数据集、训练产物、缓存和 Python 生成文件。 |
| [ACT/README.md](README.md) | 操作指南，按准备环境、校准、采集、训练、评估的顺序提供命令和排查方法。 |
| `PROJECT_OVERVIEW.md` | 本文，串联工程流程、文件职责与代码阅读顺序。 |

训练循环、反向传播和 ACT 网络由环境中的 LeRobot 包实现。定位批次更新可从 `lerobot/scripts/lerobot_train.py` 的 `update_policy()` 进入，查看网络与损失可从 `lerobot/policies/act/modeling_act.py` 的 `ACTPolicy` 进入。[LeRobot 0.4.4 源码](https://github.com/huggingface/lerobot/tree/v0.4.4/src/lerobot)

## 录制、训练和评估生成的文件

### 双相机数据集目录（v2、v3）

| 文件或路径 | 作用 |
| --- | --- |
| `meta/info.json` | 数据集总回合数、总帧数、帧率、字段定义和文件布局。检查是否录到了两路图像时从这里看。 |
| `meta/stats.json` | 各字段的统计量，例如均值和标准差，供训练构建数据处理器使用。 |
| `meta/tasks.parquet` | 任务编号与文本的对应表，逐帧数据用 `task_index` 关联任务描述。 |
| `meta/episodes/*/*.parquet` | 回合索引，保存每条示范的帧范围和对应的视频时间范围。 |
| `data/*/*.parquet` | 逐帧表格，保存关节状态、动作、种子、时间戳、回合号和帧号等字段。 |
| `videos/observation.images.front/*/*.mp4` | 固定相机录像，按数据集的回合索引定位具体示范。 |
| `videos/observation.images.wrist/*/*.mp4` | 腕部相机录像，与固定相机和逐帧表格共享采集时序。 |

### `ACT/outputs/`

| 文件或路径 | 作用 |
| --- | --- |
| `so101_act_v2_dual.log` | `tee` 保存的训练日志，包含进度、loss、梯度和检查点保存记录。 |
| `so101_act_v2_dual/checkpoints/<步数>/` | 对应累计训练步数的快照。`checkpoints/last` 指向最近一次保存的目录。 |
| `pretrained_model/config.json` | 该检查点的策略配置，包括相机输入、动作维度、网络结构和分块参数。 |
| `pretrained_model/model.safetensors` | ACT 的模型权重，包括视觉主干。 |
| `pretrained_model/train_config.json` | 本次训练实际采用的配置，也是续训时读取的配置文件。 |
| `pretrained_model/policy_preprocessor.json` 与 `policy_preprocessor_step_3_normalizer_processor.safetensors` | 输入处理步骤及其统计量，让部署时的相机与关节输入使用训练时的归一化方式。 |
| `pretrained_model/policy_postprocessor.json` 与 `policy_postprocessor_step_0_unnormalizer_processor.safetensors` | 输出处理步骤及其统计量，把归一化的预测动作还原为关节角与夹爪百分比。 |
| `training_state/training_step.json` | 检查点对应的累计更新步数。 |
| `training_state/optimizer_param_groups.json` 与 `optimizer_state.safetensors` | 优化器的参数分组和内部状态，用于续训。 |
| `training_state/rng_state.safetensors` | 续训时恢复的随机数状态。 |
| 评估目录下的 `summary.json` 与 `seed_*.mp4` | 前者记录检查点实际路径、动作执行配置、闭环成功率和逐种子结果，后者是开启录像时保存的固定视角回合视频。 |
| `act_loss.png` | 绘图脚本默认生成的训练 loss 曲线，可由 `--output` 改名。 |

调用 `ACT.evaluate` 时把整个 `pretrained_model/` 传给 `--checkpoint`。若路径经过 `last`，评估在启动时解析出实际步数目录，用它加载权重、处理器并写入报告。处理器需要归一化或反归一化而缺少对应统计量时，评估会在加载阶段报错。续训时从同一个目录里的 `train_config.json` 启动，LeRobot 还会读取旁边的 `training_state/`。[训练与续训命令](README.md#4-训练-act) · [评估命令](README.md#5-部署并评估)

## 按调用顺序阅读

1. 从 `control.py` 的 `action()` 阅读手柄速度如何变成关节目标，再到 `solve_step()` 看限位和阻尼如何进入求解。[逆运动学](../sim/so101/control.py)
2. 看 `dataset.py` 的 `add_step()` 如何对齐观测和动作，再进 `env.py` 的 `step()` 看执行和成功判定。[数据写入](../sim/so101/dataset.py) · [物理仿真](../sim/so101/env.py)
3. 沿 LeRobot 的 `update_policy() → ACTPolicy.forward() → ACT.forward()` 阅读预测、损失和反向传播。再看工程的 `run_episode()` 如何调用 `select_action()`，把同一模型接回仿真。[闭环评估](../sim/so101/evaluation.py)

## 复用到后续策略

ACT 和 `Diffusion_Policy/` 默认读取根目录 `datasets/so101_pick_place_v2_dual` 中的示范，并复用 `sim/so101/` 的场景、执行循环和成功判定。后续接入 OpenVLA 或 π₀ 时，也可复用根目录的手柄模块、采集逻辑和 LeRobot 数据集，并按策略的输入、动作表示和权重格式适配。`env.sh` 将模型和依赖下载缓存集中到项目级 `.cache/`。[Diffusion Policy 实验指南](../Diffusion_Policy/README.md) · [项目缓存](../env.sh)
