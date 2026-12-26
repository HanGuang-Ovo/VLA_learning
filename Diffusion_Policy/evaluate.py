"""Run a local LeRobot Diffusion Policy checkpoint in the shared SO-101 simulator."""

import argparse
from copy import copy
from pathlib import Path

from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
import torch

from sim.so101.evaluation import (
    add_rollout_arguments,
    evaluate,
    load_policy_config,
    restore_policy,
    validate_rollout_args,
)


class OverlapDiffusionPolicy(DiffusionPolicy):
    """Reuse the previous plan's overlapping arm targets at the next replan."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        # 队列长度决定执行几步。采样器额外保留下一次规划可用的预测。
        self.diffusion.config = copy(config)
        available = config.horizon - config.n_obs_steps + 1
        self.diffusion.config.n_action_steps = min(2 * config.n_action_steps, available)

    def reset(self):
        super().reset()
        self.previous_tail = None

    def predict_action_chunk(self, batch, noise=None):
        plan = super().predict_action_chunk(batch, noise=noise)
        steps = self.config.n_action_steps
        current = plan[:, :steps].clone()
        if self.previous_tail is not None:
            overlap = self.previous_tail.shape[1]
            current[:, :overlap, :-1] = (current[:, :overlap, :-1] + self.previous_tail) * 0.5
        self.previous_tail = plan[:, steps:, :-1]
        return current


def load_policy(
    checkpoint: Path,
    device: torch.device,
    *,
    num_inference_steps: int | None = None,
    n_action_steps: int | None = None,
    overlap_ensemble: bool = False,
):
    config = load_policy_config(checkpoint, "diffusion")
    if num_inference_steps is not None:
        config.num_inference_steps = num_inference_steps
    if (
        config.num_inference_steps is not None
        and not 1 <= config.num_inference_steps <= config.num_train_timesteps
    ):
        raise ValueError(f"反向去噪步数须在 1–{config.num_train_timesteps} 之间。")

    if n_action_steps is not None:
        config.n_action_steps = n_action_steps
    # 预测序列从最早的观测开始，执行时跳过当前观测之前的动作。
    max_action_steps = config.horizon - config.n_obs_steps + 1
    if not 1 <= config.n_action_steps <= max_action_steps:
        raise ValueError(f"每次规划的执行步数须在 1–{max_action_steps} 之间。")
    if overlap_ensemble and config.n_action_steps == max_action_steps:
        raise ValueError("--overlap-ensemble 需要为下次规划至少保留一步，请调小 --n-action-steps。")
    policy_class = OverlapDiffusionPolicy if overlap_ensemble else DiffusionPolicy
    return restore_policy(checkpoint, config, policy_class, device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_rollout_arguments(parser, "Diffusion Policy")
    parser.add_argument("--num-inference-steps", type=int, help="override the checkpoint's denoising steps")
    parser.add_argument("--n-action-steps", type=int, help="override the number of actions executed before replanning")
    parser.add_argument("--overlap-ensemble", action="store_true",
                        help="average overlapping arm targets from consecutive plans; use the new gripper target")
    parser.add_argument("--policy-seed", type=int, default=42, help="seed for diffusion sampling (default: 42)")
    args = parser.parse_args()
    validate_rollout_args(parser, args)
    if not 0 <= args.policy_seed < 2**64:
        parser.error("--policy-seed must be in [0, 2**64)")

    device = torch.device(args.device)
    try:
        policy, preprocessor, postprocessor = load_policy(
            args.checkpoint, device,
            num_inference_steps=args.num_inference_steps, n_action_steps=args.n_action_steps,
            overlap_ensemble=args.overlap_ensemble,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    torch.manual_seed(args.policy_seed)
    evaluate(
        args, policy, preprocessor, postprocessor, device, policy_name="Diffusion Policy",
        summary_metadata={
            "n_obs_steps": policy.config.n_obs_steps,
            "horizon": policy.config.horizon,
            "noise_scheduler_type": policy.config.noise_scheduler_type,
            "num_inference_steps": policy.diffusion.num_inference_steps,
            "policy_seed": args.policy_seed,
            "overlap_ensemble": args.overlap_ensemble,
        },
    )


if __name__ == "__main__":
    main()
