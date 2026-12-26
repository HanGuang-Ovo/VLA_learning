"""Load local LeRobot policies and run them in the SO-101 simulator."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
import torch

from sim.so101.env import (
    ACTION, CAMERA, EVAL_SEED_START, FPS, HEIGHT, JOINTS, MAX_STEPS, STATE, TASK, WIDTH, WRIST_CAMERA,
    PickPlace,
)


def load_policy_config(checkpoint: Path, expected_type: str) -> PreTrainedConfig:
    # 一个策略检查点还包含输入和输出处理配置，归一化所用的统计量随这些配置一起加载。
    required = ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")
    for filename in required:
        if not (checkpoint / filename).is_file():
            raise FileNotFoundError(f"检查点缺少 {filename}，请选择 checkpoints 下的 pretrained_model 目录。")
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.type != expected_type:
        raise ValueError(f"此入口需要 {expected_type.upper()} 检查点，收到 {config.type}")
    # 检查点保存的图像形状是 C×H×W，状态和动作都必须符合仿真六维接口。
    features = {key: tuple(spec.shape) for key, spec in config.input_features.items()}
    front_inputs = {STATE: (len(JOINTS),), CAMERA: (3, HEIGHT, WIDTH)}
    dual_inputs = {**front_inputs, WRIST_CAMERA: (3, HEIGHT, WIDTH)}
    action_feature = config.output_features.get(ACTION)
    if (
        features not in (front_inputs, dual_inputs)
        or action_feature is None
        or tuple(action_feature.shape) != (len(JOINTS),)
    ):
        raise ValueError(f"检查点需要输入 {front_inputs} 或 {dual_inputs}，动作需要 {len(JOINTS)} 维。")
    return config


def _check_normalization_stats(pipeline, features) -> None:
    # LeRobot 会原样返回缺少统计量的字段。仿真接口要求动作已还原到度和百分比。
    for step in pipeline.steps:
        if not isinstance(step, (NormalizerProcessorStep, UnnormalizerProcessorStep)):
            continue
        selected = step.normalize_observation_keys
        for key in features.keys() & step.features.keys():
            if key != ACTION and selected is not None and key not in selected:
                continue
            mode = step.norm_map.get(step.features[key].type, NormalizationMode.IDENTITY)
            if mode != NormalizationMode.IDENTITY and key not in step.stats:
                raise ValueError(f"检查点的 {pipeline.name} 缺少 {key} 的 {mode.value} 统计量。")


def restore_policy(checkpoint: Path, config: PreTrainedConfig, policy_class, device: torch.device):
    config.device = str(device)
    # 检查点包含视觉主干权重，关闭额外的 ImageNet 权重初始化，直接从本地恢复模型。
    config.pretrained_backbone_weights = None
    policy = policy_class.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True)
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    _check_normalization_stats(preprocessor, config.input_features)
    _check_normalization_stats(postprocessor, config.output_features)
    return policy, preprocessor, postprocessor


@torch.inference_mode()
def run_episode(
    env, policy, preprocessor, postprocessor, device, max_steps, *, joint_filter_alpha, video=None, viewer=None,
):
    # 每回合清空策略缓存，包括历史观测、动作队列或时序集成。
    policy.reset()
    previous_joint_target = None
    cameras = tuple(policy.config.image_features)
    for _ in range(max_steps):
        if viewer is not None:
            started = time.monotonic()
            if not viewer.is_running() or viewer.request == "reset":
                return False
        observation = env.observation(cameras)
        if video is not None:
            video.append_data(observation[CAMERA])
        # 预处理使用训练时保存的归一化参数，后处理把策略输出还原为关节角度和夹爪百分比。
        inputs = prepare_observation_for_inference(observation, device, task=TASK)
        # 队列模式按需生成动作块，ACT 时序集成则每个控制步重新预测。
        policy_action = postprocessor(policy.select_action(preprocessor(inputs))).squeeze(0).cpu().numpy()
        action = policy_action
        if joint_filter_alpha < 1.0 and previous_joint_target is not None:
            # 新目标和上一步实际下发的目标加权。保留最后一维夹爪指令的时序。
            action = action.copy()
            action[:-1] = joint_filter_alpha * action[:-1] + (1 - joint_filter_alpha) * previous_joint_target
        applied_action = env.step(action)
        if joint_filter_alpha < 1.0:
            # 以限位裁剪后的目标为滤波状态，避免越界目标影响后续动作。
            previous_joint_target = applied_action[:-1]
        if viewer is not None:
            viewer.add_joint_targets(policy_action[:-1], action[:-1])
            viewer.sync()
            time.sleep(max(0.0, 1.0 / FPS - (time.monotonic() - started)))
        if env.success:
            break
    return True


def rollout(env, policy, preprocessor, postprocessor, device, seed, max_steps, video_path, *, joint_filter_alpha=1.0):
    import imageio.v2 as imageio

    env.reset(seed)
    writer = imageio.get_writer(video_path, fps=FPS, codec="libx264") if video_path else nullcontext(None)
    with writer as video:
        run_episode(
            env, policy, preprocessor, postprocessor, device, max_steps,
            joint_filter_alpha=joint_filter_alpha, video=video,
        )
        if video is not None:
            # 上面的视频帧在执行动作前采集，补一帧最终画面可看到最后一步的结果。
            video.append_data(env.image())
    return {
        "seed": seed,
        "success": env.success,
        "steps": env.steps,
        "lifted": env.lifted,
        "cube_final_xyz_m": env.data.body("cube").xpos.tolist(),
    }


def interactive_rollout(env, policy, preprocessor, postprocessor, device, args, *, policy_name: str) -> None:
    from sim.so101.viewer import PlacementViewer, viewer_context

    env.reset(args.seed_start)
    with viewer_context(env, PlacementViewer) as viewer:
        print("左键点击桌面摆放积木，点击 Start 开始，点击 Reset 复位，Esc 退出。", flush=True)
        while viewer.is_running():
            request, viewer.request = viewer.request, None
            if request == "reset":
                env.reset(args.seed_start)
                viewer.clear_joint_targets()
                viewer.can_start = True
                viewer.status = "Click the table to place the cube"
            elif request == "start":
                viewer.status = f"Running {policy_name}"
                viewer.sync()
                print(f"开始执行，积木起点 [m] {env.data.body('cube').xpos.round(3)}", flush=True)
                completed = run_episode(
                    env, policy, preprocessor, postprocessor, device, args.max_steps,
                    joint_filter_alpha=args.joint_filter_alpha, viewer=viewer,
                )
                if completed:
                    result = "Success" if env.success else "Timed out"
                    viewer.status = f"{result} ({env.steps} steps) - Click Reset"
                    print(f"成功 {env.success}，步数 {env.steps}，已抬升 {env.lifted}", flush=True)
            viewer.sync()
            time.sleep(1.0 / FPS)


def add_rollout_arguments(parser: argparse.ArgumentParser, policy_name: str) -> None:
    # 训练可能在评估期间更新 last 链接，加载权重和写报告必须使用同一个快照。
    parser.add_argument("--checkpoint", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--output", type=Path, help="report directory (required for batch evaluation)")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--episodes", type=int, default=20, help="number of batch episodes (default: 20)")
    parser.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument(
        "--joint-filter-alpha", type=float, default=1.0,
        help="weight of the new target for the five arm joints, in (0, 1]; 1 disables filtering",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--video", action="store_true", help="save one MP4 per batch episode")
    mode.add_argument("--interactive", action="store_true", help=f"place the cube and run {policy_name} in a MuJoCo window")


def validate_rollout_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.interactive and args.output is not None:
        parser.error("--output is only supported in batch evaluation")
    if not args.interactive and args.output is None:
        parser.error("--output is required for batch evaluation")
    if (not args.interactive and args.episodes < 1) or args.max_steps < 1 or args.seed_start < 0:
        parser.error("episodes and max-steps must be positive; seed-start must be nonnegative")
    if not 0 < args.joint_filter_alpha <= 1:
        parser.error("--joint-filter-alpha must be greater than 0 and at most 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch 没有检测到 CUDA。检查 NVIDIA 驱动，或用 --device cpu 验证。")


def evaluate(args, policy, preprocessor, postprocessor, device, *, policy_name: str, summary_metadata: dict) -> None:
    env = PickPlace(args.model)
    try:
        if args.interactive:
            interactive_rollout(env, policy, preprocessor, postprocessor, device, args, policy_name=policy_name)
            return
        args.output.mkdir(parents=True, exist_ok=False)
        episodes = []
        for seed in range(args.seed_start, args.seed_start + args.episodes):
            video_path = args.output / f"seed_{seed}.mp4" if args.video else None
            result = rollout(
                env, policy, preprocessor, postprocessor, device, seed, args.max_steps, video_path,
                joint_filter_alpha=args.joint_filter_alpha,
            )
            episodes.append(result)
            print(f"种子 {seed}，成功 {result['success']}，步数 {result['steps']}", flush=True)
    finally:
        env.close()

    # 在同一批摆位种子上比较结果时，lifted 能辅助区分抓取阶段和后续放置阶段。
    successes = sum(episode["success"] for episode in episodes)
    summary = {
        "checkpoint": str(args.checkpoint),
        "task": TASK,
        "fps": FPS,
        "max_steps": args.max_steps,
        "joint_filter_alpha": args.joint_filter_alpha,
        "n_action_steps": policy.config.n_action_steps,
        **summary_metadata,
        "successes": successes,
        "total": len(episodes),
        "success_rate": successes / len(episodes),
        "episodes": episodes,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"成功 {successes}/{len(episodes)}，报告 {args.output / 'summary.json'}")
