"""Local LeRobotDataset v3 recording and replay."""

import json
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np

from .env import ACTION, CAMERAS, FPS, HEIGHT, JOINTS, MAX_STEPS, ROBOT_TYPE, STATE, TASK, WIDTH


# 保存每回合的随机种子，回放可据此恢复积木起点。
SEED = "sim.seed"


def create_dataset(root: Path, repo_id: str) -> LeRobotDataset:
    # 状态和动作都是固定顺序的六维向量。图像在录制端按 H×W×C 提交给视频编码器。
    features = {
        STATE: {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)},
        ACTION: {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)},
        SEED: {"dtype": "int64", "shape": (1,), "names": ["seed"]},
    }
    for camera in CAMERAS:
        features[camera] = {"dtype": "video", "shape": (HEIGHT, WIDTH, 3), "names": ["height", "width", "channels"]}
    return LeRobotDataset.create(
        repo_id=repo_id,
        root=root,
        robot_type=ROBOT_TYPE,
        fps=FPS,
        features=features,
        video_backend="pyav",
        vcodec="h264",
        streaming_encoding=True,
        # 队列容量覆盖一个完整回合，给后台编码留下余量，让每路视频与动作记录保持同步。
        encoder_queue_maxsize=MAX_STEPS,
        encoder_threads=2,
    )


def add_step(dataset, env, action: np.ndarray, seed: int) -> None:
    # 先采集时刻 t 的两路图像和关节状态，再执行 t 到 t+1 的位置目标。
    # 写入的数据是一对当前观测和随后的动作，ACT 训练时会从相邻记录构造动作块。
    observation = env.observation(tuple(CAMERAS))
    applied = env.step(action)
    dataset.add_frame({**observation, ACTION: applied, SEED: np.array([seed], dtype=np.int64), "task": TASK})


def open_dataset(root: Path, episode: int | None = None) -> LeRobotDataset:
    root = root.resolve()
    # meta/episodes 记录已保存回合及其索引，先确认录制已经写出了可读回合。
    info = json.loads((root / "meta/info.json").read_text())
    if info["total_episodes"] < 1 or not (root / "meta/episodes").is_dir():
        raise ValueError(f"{root} 没有已写完的回合。")
    if episode is not None and not 0 <= episode < info["total_episodes"]:
        raise ValueError(f"回合编号须在 0–{info['total_episodes'] - 1} 范围内。")
    return LeRobotDataset(
        repo_id=f"local/{root.name}",
        root=root,
        episodes=None if episode is None else [episode],
        video_backend="pyav",
    )
