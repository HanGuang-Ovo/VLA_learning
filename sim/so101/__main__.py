"""Run the shared SO-101 simulation and demonstration workflow."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import signal
import time

from gamepad import enumerate_gamepads
import mujoco
import numpy as np

from .control import CartesianController, add_gamepad_options, gamepad_source
from .env import (
    ACTION, CAMERA, CAMERAS, EVAL_SEED_START, FPS, JOINTS, MAX_STEPS, MODEL_REPO, MODEL_REVISION,
    ROOT, STATE, WRIST_CAMERA, PickPlace, cached_model, hub_cache,
)
from .viewer import viewer_context


def fetch_assets() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL_REPO, revision=MODEL_REVISION, allow_patterns=["robotstudio_so101/**"], cache_dir=hub_cache()
    )
    print(cached_model())


def pace(started: float) -> None:
    # 给输入、物理推进和渲染预留本帧时间，只睡掉 1/FPS 中剩余的部分。
    time.sleep(max(0.0, 1.0 / FPS - (time.monotonic() - started)))


def calibrate(env, args) -> None:
    # 校准入口读取固定种子的初始状态，可以单独预览相机或检查手柄轴值与按键。
    env.reset(args.seed)
    print("初始观测（五个关节角为度，夹爪为百分比）")
    for name, val, low, high in zip(JOINTS, env.state(), env.from_radians(env.low), env.from_radians(env.high)):
        print(f"  {name:<14} {val:7.2f}，目标范围 [{low:.2f}, {high:.2f}]")
    print(f"末端点 [m] {env.data.site_xpos[env.tool_site].round(3)}")
    print(f"积木起点 [m] {env.data.body('cube').xpos.round(3)}，种子 {args.seed}")
    if args.image:
        from PIL import Image

        args.image.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(env.image()).save(args.image)
        print(f"固定相机画面已保存至 {args.image}")
    if args.check_gamepad:
        with gamepad_source(args) as source:
            print(f"已打开 {source.device.label}，依次拨动三个轴、按下开合和复位键。Ctrl+C 结束。")
            while True:
                start = time.monotonic()
                velocity = source.read()
                if source.consume_input_loss():
                    print("\n手柄事件队列溢出，正在重新同步输入。", flush=True)
                events = [name for name, code in (
                    ("close", args.close_button), ("open", args.open_button), ("reset", args.reset_button)
                ) if source.consume_button_press(code)]
                print(f"\rXYZ [m/s] {str(velocity.round(3)):<32}", end="", flush=True)
                if events:
                    print(f"按键 {' '.join(events)}")
                pace(start)


def manual(env, args, create_recording=None, should_stop=lambda: False) -> None:
    # teleop 和 record 共用此循环。record 传入数据集工厂，随后在同一处推进仿真和写入帧。
    seed = args.seed
    env.reset(seed)
    controller = CartesianController(env)
    with gamepad_source(args) as source, viewer_context(env) as viewer:
        print(f"已打开 {source.device.label}")
        dataset = None
        if create_recording is not None:
            from .dataset import add_step

            dataset = create_recording()
        try:
            print(f"种子 {seed}，拨动摇杆或按夹爪键开始。复位键重置回合。", flush=True)
            while viewer.is_running() and not should_stop():
                started = time.monotonic()
                # read 获取本帧的速度和按键快照。按键按下事件只消费一次，避免按住时反复触发复位。
                velocity = source.read()
                close = source.consume_button_press(args.close_button)
                release = source.consume_button_press(args.open_button)
                reset = source.consume_init_request()
                if source.consume_input_loss():
                    print("手柄事件队列溢出，正在重新同步输入。", flush=True)
                    # 未完成的示范可能跨过丢失的指令，丢弃当前回合缓冲后用新种子开始。
                    if dataset is not None and env.steps and not env.success:
                        print("当前未完成的示范将丢弃，随后继续采集。", flush=True)
                        reset = True
                if reset or env.steps >= MAX_STEPS or env.success:
                    if dataset is not None:
                        dataset.clear_episode_buffer()
                    seed += 1
                    if dataset is not None and seed >= EVAL_SEED_START:
                        raise ValueError("采集已到达预留的评估种子范围。")
                    env.reset(seed)
                    # 新建控制器，使上一回合的 IK 目标和夹爪目标随环境一起复位。
                    controller = CartesianController(env)
                    print(f"回合已重置，种子 {seed}。", flush=True)
                # 首次拨杆或操作夹爪时开始计步，之后继续保留零速度帧中的等待和夹紧过程。
                elif env.steps or np.any(velocity) or close or release:
                    if close:
                        controller.gripper = 0.0
                    if release:
                        controller.gripper = 60.0
                    action = controller.action(velocity)
                    if dataset is None:
                        env.step(action)
                    else:
                        add_step(dataset, env, action, seed)
                    if env.success:
                        print(f"完成抓放，种子 {seed}。", flush=True)
                        if dataset is not None:
                            # 通过任务判定的回合才进入正式数据集，数量达到目标时退出。
                            dataset.save_episode()
                            print(f"已保存 {dataset.num_episodes}/{args.episodes} 个回合。", flush=True)
                            if dataset.num_episodes >= args.episodes:
                                break
                    elif env.steps == MAX_STEPS:
                        print("超时，当前回合将丢弃。", flush=True)
                viewer.sync()
                pace(started)
        finally:
            if dataset is not None:
                # 退出时完成视频与元数据写入，供 inspect、replay 或训练读取。
                dataset.finalize()
                print(f"已关闭数据集 {dataset.root}，已保存 {dataset.num_episodes} 个回合。")


def inspect_dataset(args) -> None:
    from .dataset import SEED, open_dataset

    dataset = open_dataset(args.root)
    frame = dataset[0]
    print(dataset)
    print(f"FPS {dataset.fps}，任务 {frame['task']}，第一帧种子 {frame[SEED].item()}")
    # 从数据集元信息枚举实际保存的摄像头字段，兼容早期的单相机示范。
    for key in (*dataset.meta.video_keys, STATE, ACTION):
        print(f"  {key}  {tuple(frame[key].shape)}  {frame[key].dtype}")
    if args.image or args.wrist_image:
        from PIL import Image

        for key, path in ((CAMERA, args.image), (WRIST_CAMERA, args.wrist_image)):
            if path is None:
                continue
            if key not in frame:
                raise ValueError(f"数据集 {args.root} 没有相机字段 {key}。")
            # LeRobot 解码后返回 C×H×W 的浮点张量，导出 PNG 时还原为 H×W×C 的 RGB 字节。
            rgb = (frame[key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(path)
            print(f"{key} 第一帧已保存至 {path}")


def replay(env, args) -> None:
    from .dataset import SEED, open_dataset

    # 用回合种子重建摆位，再逐个向物理引擎下发已录的动作。回放画面随仿真重新渲染。
    dataset = open_dataset(args.root, args.episode)
    seed = int(dataset.hf_dataset[0][SEED].item())
    env.reset(seed)
    with (nullcontext(None) if args.headless else viewer_context(env)) as viewer:
        for frame in dataset.hf_dataset.select_columns(ACTION):
            started = time.monotonic()
            if viewer and not viewer.is_running():
                break
            env.step(frame[ACTION].numpy())
            if viewer:
                viewer.sync()
                pace(started)
    print(f"回合 {args.episode}，种子 {seed}，回放 {env.steps} 帧，成功 {env.success}")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    modes.add_parser("assets", help="download the pinned SO-101 model into the shared cache")
    modes.add_parser("gamepads", help="list detected Linux gamepads")
    for name in ("calibrate", "teleop", "record", "replay"):
        cmd = modes.add_parser(name)
        cmd.add_argument("--model", type=Path, help="override the path to the cached so101.xml")
        if name != "replay":
            add_gamepad_options(cmd)
            cmd.add_argument("--seed", type=int, default=0)
        if name == "calibrate":
            cmd.add_argument("--image", type=Path)
            cmd.add_argument("--check-gamepad", action="store_true")
        if name == "record":
            dataset_name = "so101_pick_place_v2_dual"
            cmd.add_argument("--root", type=Path, default=ROOT / "datasets" / dataset_name)
            cmd.add_argument("--repo-id", default=f"local/{dataset_name}")
            cmd.add_argument("--episodes", type=int, default=25)
        if name == "replay":
            cmd.add_argument("--root", type=Path, required=True)
            cmd.add_argument("--episode", type=int, default=0)
            cmd.add_argument("--headless", action="store_true")
    inspect = modes.add_parser("inspect", help="read back metadata and decode the first frame")
    inspect.add_argument("--root", type=Path, required=True)
    inspect.add_argument("--image", type=Path, help="save the first front camera frame")
    inspect.add_argument("--wrist-image", type=Path, help="save the first wrist camera frame")
    return cli


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    if args.mode == "assets":
        fetch_assets()
        return
    if args.mode == "gamepads":
        devices = enumerate_gamepads()
        for index, device in enumerate(devices):
            print(f"[{index}] {device.label}")
        if not devices:
            print("没有找到 Linux 游戏手柄。")
        return
    if args.mode == "inspect":
        inspect_dataset(args)
        return
    if getattr(args, "seed", 0) < 0:
        cli.error("--seed must be nonnegative")
    env = PickPlace(args.model)
    try:
        if args.mode == "calibrate":
            calibrate(env, args)
        elif args.mode == "replay":
            replay(env, args)
        elif args.mode == "teleop":
            manual(env, args)
        else:
            from .dataset import create_dataset

            if args.episodes < 1 or args.seed >= EVAL_SEED_START:
                cli.error(f"record needs --episodes >= 1 and --seed < {EVAL_SEED_START}")
            if args.root.exists():
                cli.error(f"dataset already exists: {args.root}")
            for camera in CAMERAS.values():
                if mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
                    cli.error(f"录制双相机数据需要场景中有相机 {camera}。")
            stop = False

            def request_stop(_number, _frame):
                # 捕获 Ctrl+C 后让录制循环自己退出，便于运行 finally 做完写盘。
                nonlocal stop
                stop = True

            old_handler = signal.signal(signal.SIGINT, request_stop)
            try:
                manual(env, args, lambda: create_dataset(args.root, args.repo_id), lambda: stop)
            finally:
                signal.signal(signal.SIGINT, old_handler)
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        env.close()


if __name__ == "__main__":
    main()
