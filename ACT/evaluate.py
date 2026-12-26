"""Run a local LeRobot ACT checkpoint in the shared SO-101 simulator."""

import argparse
from pathlib import Path

from lerobot.policies.act.modeling_act import ACTPolicy
import torch

from sim.so101.evaluation import (
    add_rollout_arguments,
    evaluate,
    load_policy_config,
    restore_policy,
    validate_rollout_args,
)


def load_policy(
    checkpoint: Path, device: torch.device, *,
    temporal_ensemble_coeff: float | None = None, disable_temporal_ensemble: bool = False,
):
    config = load_policy_config(checkpoint, "act")
    if disable_temporal_ensemble:
        config.temporal_ensemble_coeff = None
    else:
        # 每步重新预测，用 LeRobot 自带的时序集成融合对同一控制时刻的多次预测。
        config.n_action_steps = 1
        if temporal_ensemble_coeff is not None:
            config.temporal_ensemble_coeff = temporal_ensemble_coeff
        elif config.temporal_ensemble_coeff is None:
            config.temporal_ensemble_coeff = 0.01
    return restore_policy(checkpoint, config, ACTPolicy, device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_rollout_arguments(parser, "ACT")
    ensemble = parser.add_mutually_exclusive_group()
    ensemble.add_argument(
        "--temporal-ensemble-coeff", type=float,
        help="override the ACT ensemble coefficient (default: checkpoint value, or 0.01)",
    )
    ensemble.add_argument(
        "--no-temporal-ensemble", dest="disable_temporal_ensemble", action="store_true",
        help="disable temporal ensembling and use the checkpoint's action queue length",
    )
    args = parser.parse_args()
    coeff = args.temporal_ensemble_coeff
    if coeff is not None and not 0 <= coeff <= torch.finfo(torch.float32).max:
        parser.error("--temporal-ensemble-coeff must be a finite nonnegative float32 value")
    validate_rollout_args(parser, args)

    device = torch.device(args.device)
    policy, preprocessor, postprocessor = load_policy(
        args.checkpoint, device, temporal_ensemble_coeff=coeff,
        disable_temporal_ensemble=args.disable_temporal_ensemble,
    )
    evaluate(
        args, policy, preprocessor, postprocessor, device, policy_name="ACT policy",
        summary_metadata={"temporal_ensemble_coeff": policy.config.temporal_ensemble_coeff},
    )


if __name__ == "__main__":
    main()
