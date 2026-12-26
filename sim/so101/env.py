"""Shared SO-101 scene, action contract and grasp success criterion."""

from pathlib import Path
import os

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = "lerobot/so101-tabletop-mujoco"
# 模型的版本，用于从 Hugging Face Hub 下载正确的模型文件。
MODEL_REVISION = "4684f500b94d07194f2c860314c4e27cb9349e8c"
MODEL_FILE = Path("robotstudio_so101/so101.xml")
SCENE_FILE = Path(__file__).with_name("scene.xml")
# FPS 是遥操作、数据和策略的控制频率。物理积分的步长由场景 XML 单独设置。
FPS = 30
HEIGHT, WIDTH = 240, 320
MAX_STEPS = 30 * FPS
TASK = "Pick up the red cube and place it in the fixed green tray."
ROBOT_TYPE = "so101_follower"
# 数据键与 MuJoCo 相机名分开。腕部相机随机器人模型加载，固定相机定义在 scene.xml。
CAMERA = "observation.images.front"
WRIST_CAMERA = "observation.images.wrist"
CAMERAS = {CAMERA: "front", WRIST_CAMERA: "wrist_cam"}
STATE = "observation.state"
ACTION = "action"
# 状态和动作共用此顺序。前五项使用度，夹爪使用 0 到 100 的开合百分比。
# 状态读取实际关节位置，动作保存执行器的绝对位置目标。
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# HOME 是机械臂的初始位置，夹爪张开 30%，积木在桌面上。
HOME = (0.0, -15.0, 18.0, 87.0, 0.0, 30.0)
# 评估时的随机种子起点，连续九个种子覆盖九宫格单元。
EVAL_SEED_START = 10_000
# 积木中心在 XY 平面的整个九宫格区域内随机摆放。两个值是该区域沿 X、Y 的半宽（米）。
CUBE_SPAWN_HALF_RANGE = np.array([0.060, 0.060])


def hub_cache() -> Path:
    return Path(os.environ.get("HF_HUB_CACHE", ROOT / ".cache/huggingface/hub")).expanduser()


def cached_model() -> Path:
    return hub_cache() / "models--lerobot--so101-tabletop-mujoco" / "snapshots" / MODEL_REVISION / MODEL_FILE


class PickPlace:
    def __init__(self, model_path: Path | None = None):
        model_path = model_path or cached_model()
        if not model_path.is_file():
            raise FileNotFoundError(f"找不到 SO-101 模型 {model_path}。先运行 python -m sim.so101 assets。")
        # 场景提供桌面、积木和托盘，机械臂从缓存的 XML 载入并挂到 so101_mount。
        # 合并前把时间步和求解器迭代次数同步到机械臂模型。
        scene = mujoco.MjSpec.from_file(str(SCENE_FILE))
        arm = mujoco.MjSpec.from_file(str(model_path))
        arm.option.timestep = scene.option.timestep
        arm.option.iterations = scene.option.iterations
        arm.option.ls_iterations = scene.option.ls_iterations
        scene.attach(arm, site=scene.site("so101_mount"), prefix="")
        self.model = scene.compile()
        self.data = mujoco.MjData(self.model)
        # qpos 存位置配置，qvel 存广义速度，ctrl 存执行器目标，三者各有索引。
        # 自由关节会用四元数表示姿态，因此位置和速度的索引不能直接互换。
        self.joints = [self.model.joint(name).id for name in JOINTS]
        self.qpos_ids = self.model.jnt_qposadr[self.joints]
        self.dof_ids = self.model.jnt_dofadr[self.joints]
        self.actuators = [self.model.actuator(name).id for name in JOINTS]
        self.low, self.high = self.model.actuator_ctrlrange[self.actuators].T.copy()
        self.cube_qpos = self.model.joint("cube_free").qposadr[0]
        self.cube_dof = self.model.joint("cube_free").dofadr[0]
        self.tool_site = self.model.site("gripperframe").id
        self.gripper_body = self.model.body("gripper").id
        # 默认物理积分为 240 Hz，每个 30 Hz 控制步连续积分 8 次。
        self.substeps = round(1 / (FPS * self.model.opt.timestep))
        self.renderer = None

    def to_radians(self, action: np.ndarray) -> np.ndarray:
        # 关节角直接转弧度，夹爪百分比映射到自身执行器的控制范围，最终统一裁剪。
        target = np.deg2rad(action.astype(np.float64))
        target[-1] = self.low[-1] + action[-1] / 100 * (self.high[-1] - self.low[-1])
        return np.clip(target, self.low, self.high)

    def from_radians(self, angles: np.ndarray) -> np.ndarray:
        # 将 MuJoCo 内部位置还原为对外格式，供状态读取和记录实际下发的目标使用。
        action = np.rad2deg(angles).astype(np.float32)
        action[-1] = 100 * (angles[-1] - self.low[-1]) / (self.high[-1] - self.low[-1])
        return action

    def reset(self, seed: int) -> None:
        mujoco.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(seed)
        # seed % 9 选九宫格单元，种子驱动的随机数决定格内 XY 位置。连续九个种子覆盖九格。
        # 只平移积木的 XY，保留 XML 的初始高度和姿态。回放用同一种子重建摆位。
        cell_size = 2 * CUBE_SPAWN_HALF_RANGE / 3
        cell = np.array(divmod(seed % 9, 3))
        lower = -CUBE_SPAWN_HALF_RANGE + cell * cell_size
        self.data.qpos[self.cube_qpos : self.cube_qpos + 2] += rng.uniform(lower, lower + cell_size)
        self.data.qpos[self.qpos_ids] = self.to_radians(np.asarray(HOME))
        self.data.ctrl[self.actuators] = self.data.qpos[self.qpos_ids]
        # 先刷新派生位姿，再让接触稳定四个控制周期。这段准备时间不计入回合步数。
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=4 * self.substeps)
        self.steps = 0
        self.lifted = False
        self.stable_steps = 0
        self.success = False

    def place_cube(self, xy: np.ndarray) -> None:
        # 点击桌面时恢复积木的初始高度和朝向，再更新相机能看到的位姿。
        pose = slice(self.cube_qpos, self.cube_qpos + 7)
        self.data.qpos[pose] = self.model.qpos0[pose]
        self.data.qpos[self.cube_qpos : self.cube_qpos + 2] = xy
        self.data.qvel[self.cube_dof : self.cube_dof + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def state(self) -> np.ndarray:
        return self.from_radians(self.data.qpos[self.qpos_ids])

    def image(self, camera: str = "front") -> np.ndarray:
        # 首次需要图像时创建离屏渲染器，随后切换相机复用它。图像是 H×W×3 的 RGB。
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def observation(self, cameras: tuple[str, ...] = (CAMERA,)) -> dict[str, np.ndarray]:
        # 读状态与渲染相机之间不推进物理时间，因此两路画面描述同一个状态。
        return {STATE: self.state(), **{key: self.image(CAMERAS[key]) for key in cameras}}

    def step(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action)
        if action.shape != (len(JOINTS),) or not np.isfinite(action).all():
            raise ValueError(f"动作必须包含 {len(JOINTS)} 个有限值，收到 {action}")
        # 把位置目标交给执行器，关节实际运动由 MuJoCo 的动力学和接触求解决定。
        target = self.to_radians(action)
        self.data.ctrl[self.actuators] = target
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self.steps += 1
        cube = self.data.body("cube").xpos
        tray = self.data.body("tray").xpos
        # 积木中心到过世界 z=5.5 cm 就记为已抬升，后续放下时仍保留此标志。
        self.lifted |= bool(cube[2] >= 0.055)
        rotation = self.data.body("cube").xmat.reshape(3, 3)
        # 立方体旋转后，世界轴上的包围盒半宽由旋转矩阵绝对值的行和得到。
        # XY 检查整个包围盒是否进托盘，Z 检查底部是否接近托盘内底面。
        half_extent = 0.014 * np.abs(rotation).sum(axis=1)
        inside = np.all(np.abs(cube[:2] - tray[:2]) + half_extent[:2] <= [0.038, 0.039])
        on_floor = abs(cube[2] - half_extent[2] - 0.006) < 0.004
        still = np.linalg.norm(self.data.qvel[self.cube_dof : self.cube_dof + 3]) < 0.025
        gripper_open = self.state()[-1] >= 20.0
        released = np.linalg.norm(cube - self.data.site_xpos[self.tool_site]) > 0.025
        # 用低线速度、夹爪张开和末端离开来判定放稳，所有条件连续满足约 0.4 秒才成功。
        stable = self.lifted and inside and on_floor and still and gripper_open and released
        self.stable_steps = self.stable_steps + 1 if stable else 0
        self.success |= self.stable_steps >= round(0.4 * FPS)
        # 返回裁剪后实际下发的位置目标，录制时用它作为动作标签。
        return self.from_radians(target)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
