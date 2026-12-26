"""Gamepad input and MuJoCo Jacobian IK for the SO-101 task."""

# 遥操作的数据流是手柄轴值 → 世界坐标系 XYZ 速度 → 末端目标位置 → 关节位置目标。
# 本文件负责速度到关节目标的逆运动学，实际的接触和关节运动由 env.py 推进仿真。

from pathlib import Path

import mujoco
import numpy as np

from gamepad import ABS_RY, ABS_X, ABS_Y, BTN_TR, GamepadCommandSource, GamepadMapping, select_gamepad

from .env import FPS, PickPlace


def add_gamepad_options(parser) -> None:
    # 设备路径和设备列表索引是两种设备选择方式，命令行只接受其中一种。
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gamepad-device", type=str)
    device.add_argument("--gamepad-index", type=int)
    # 世界 X/Y 对应左摇杆的纵轴/横轴，世界 Z 对应右摇杆纵轴。
    # Linux 轴正方向可与期望运动方向相反，由 signs 逐轴翻转。
    parser.add_argument("--axes", nargs=3, type=int, default=(ABS_Y, ABS_X, ABS_RY), metavar=("X", "Y", "Z"))
    parser.add_argument("--signs", nargs=3, type=float, choices=(-1.0, 1.0), default=(-1.0, -1.0, -1.0))
    parser.add_argument("--speed", type=float, default=0.07, help="Cartesian speed limit in m/s")
    parser.add_argument("--deadzone", type=float, default=0.1)
    parser.add_argument("--close-button", type=int, default=304)
    parser.add_argument("--open-button", type=int, default=305)
    parser.add_argument("--reset-button", type=int, default=BTN_TR)
    parser.add_argument("--deadman-button", type=int)


def gamepad_source(args) -> GamepadCommandSource:
    # 提前检查按键和轴的编号，防止复位、夹爪开合和速度控制共享同一事件。
    buttons = [args.close_button, args.open_button, args.reset_button]
    if args.deadman_button is not None:
        buttons.append(args.deadman_button)
    if len(set(buttons)) != len(buttons) or any(not 0 <= button < 512 for button in buttons):
        raise ValueError("手柄按键必须使用互不相同的 Linux 按键码（0–511）。")
    if len(set(args.axes)) != 3 or any(not 0 <= axis < 64 for axis in args.axes):
        raise ValueError("需要三个不同的 Linux 绝对轴码（0–63）。")
    path = Path(args.gamepad_device) if args.gamepad_device else None
    return GamepadCommandSource(
        select_gamepad(path, args.gamepad_index),
        (args.speed,) * 3,
        deadzone=args.deadzone,
        mapping=GamepadMapping(*args.axes, *args.signs),
        deadman_button=args.deadman_button,
        init_button=args.reset_button,
    )


class CartesianController:
    """Translate XYZ velocity to position targets with a downward gripper."""

    # 方向误差由单位向量之差得到。乘权重后与米制位置误差一起求解，优先保证末端位置。
    orientation_weight = 0.012
    # 一次 solve_step 的关节增量以求解起点为基准，最大 0.04 rad，约 2.3°。
    max_joint_step = 0.04

    def __init__(self, env: PickPlace):
        self.env = env
        # 独立的 MjData 用于试算候选关节角，搜索过程中不会推进物理仿真。
        # 雅可比各有 3 行和 nv 列，分别把广义速度映射为世界系的线速度和角速度。
        self.ik_data = mujoco.MjData(env.model)
        self.jac_pos = np.empty((3, env.model.nv))
        self.jac_rot = np.empty_like(self.jac_pos)
        # 前四个关节参与 IK，腕部滚转保持原目标，夹爪开合由按键单独控制。
        # qpos_ids 用于读写配置，dof_ids 用于选雅可比的速度列。
        self.qpos_ids = env.qpos_ids[:4]
        self.dof_ids = env.dof_ids[:4]
        self.command = env.data.ctrl[env.actuators].copy()
        self.gripper = env.from_radians(self.command)[-1]
        self.ik_data.qpos[:] = env.data.qpos
        self.ik_data.qpos[env.qpos_ids] = self.command
        self.update_kinematics(self.command[:4])
        # 给手柄控制用的末端活动范围，顺序是世界 X/Y/Z，单位为米。
        self.low = np.array([0.145, -0.14, 0.013])
        self.high = np.array([0.27, 0.14, 0.15])

    def update_kinematics(self, joints: np.ndarray) -> None:
        self.ik_data.qpos[self.qpos_ids] = joints
        # 从候选角度更新刚体和末端的位置，再更新 MuJoCo 计算雅可比所需的中间量。
        mujoco.mj_kinematics(self.env.model, self.ik_data)
        mujoco.mj_comPos(self.env.model, self.ik_data)

    @property
    def position(self) -> np.ndarray:
        return self.ik_data.site_xpos[self.env.tool_site].copy()

    @property
    def direction(self) -> np.ndarray:
        # xmat 的第三列是夹爪局部 +Z 在世界系的方向，取反得到朝指尖的局部 -Z。
        return -self.ik_data.xmat[self.env.gripper_body].reshape(3, 3)[:, 2]

    def pose_error(self, target: np.ndarray) -> np.ndarray:
        # 前三项是目标位置减当前位置，后三项让指尖方向趋近世界 -Z。
        # 对齐一个方向向量约束了夹爪倾斜，绕指尖方向的滚转继续由关节目标决定。
        direction_error = np.array([0.0, 0.0, -1.0]) - self.direction
        return np.concatenate((target - self.position, self.orientation_weight * direction_error))

    def solve_step(self, joints: np.ndarray, target: np.ndarray) -> np.ndarray:
        # 把执行器的控制范围与关节角步长限制取交集。三次迭代都使用同一组上下限。
        low = np.maximum(self.env.low[:4], joints - self.max_joint_step)
        high = np.minimum(self.env.high[:4], joints + self.max_joint_step)
        for _ in range(3):
            error = self.pose_error(target)
            cost = error @ error
            if cost < 1e-12:
                break
            mujoco.mj_jacSite(self.env.model, self.ik_data, self.jac_pos, self.jac_rot, self.env.tool_site)
            # 方向向量的变化率等于角速度与方向的叉积。拼接后得到 6×4 的任务雅可比。
            direction_jac = np.cross(self.jac_rot[:, self.dof_ids].T, self.direction).T
            jac = np.vstack((self.jac_pos[:, self.dof_ids], self.orientation_weight * direction_jac))

            # 已经在限位且还要继续向外的关节，本轮增量固定为零，再用剩余关节重算。
            free = np.ones(4, dtype=bool)
            delta = np.zeros(4)
            while free.any():
                active = jac[:, free]
                # 阻尼最小二乘求解 (JᵀJ + λ²I) Δq = Jᵀe，λ = 0.012。
                # 阻尼抑制接近奇异位姿时过大的关节增量，与上面的姿态权重作用不同。
                delta[free] = np.linalg.solve(
                    active.T @ active + 0.012**2 * np.eye(active.shape[1]), active.T @ error
                )
                at_lower_limit = (joints <= low + 1e-8) & (delta < 0)
                at_upper_limit = (joints >= high - 1e-8) & (delta > 0)
                blocked = free & (at_lower_limit | at_upper_limit)
                if not blocked.any():
                    break
                free[blocked] = False
                delta[blocked] = 0

            # 用正运动学检验实际误差是否下降。整步效果差时尝试半步和四分之一步。
            for scale in (1.0, 0.5, 0.25):
                candidate = np.clip(joints + scale * delta, low, high)
                self.update_kinematics(candidate)
                remaining = self.pose_error(target)
                if remaining @ remaining < cost:
                    joints = candidate
                    break
            else:
                # 各个候选都没有改善时，把试算状态恢复到最后一次接受的角度。
                self.update_kinematics(joints)
                break
        return joints

    def action(self, velocity: np.ndarray) -> np.ndarray:
        # 摇杆归零时保留手臂的位置目标，夹爪按键仍可独立改变开合目标。
        if np.any(velocity):
            joints = self.command[:4]
            measured = self.env.data.qpos[self.qpos_ids]
            if np.max(np.abs(joints - measured)) > 0.08:
                # 接触等原因会让实测角度跟不上指令。偏差超过 0.08 rad 时，从实测姿态重新求解。
                joints = np.clip(measured, self.env.low[:4], self.env.high[:4])
                self.update_kinematics(joints)
            position = self.position
            # m/s 除以 FPS 得到本帧位移。在工作区外只允许保持或往回走，不让目标继续越界。
            displacement = np.clip(
                velocity / FPS, np.minimum(self.low - position, 0), np.maximum(self.high - position, 0)
            )
            if np.any(displacement):
                joints = self.solve_step(joints, position + displacement)
            self.command[:4] = joints
        # 对外返回数据集约定的六维绝对目标，前五项是度，最后一项是夹爪开合百分比。
        action = self.env.from_radians(self.command)
        action[-1] = self.gripper
        return action
