"""Regression checks for local checkpoint evaluation, without trained weights or a GPU."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors

from sim.so101.env import ACTION, STATE
from sim.so101.evaluation import _check_normalization_stats, add_rollout_arguments
from Diffusion_Policy.evaluate import OverlapDiffusionPolicy


class OverlapTests(unittest.TestCase):
    def test_joint_alignment_gripper_and_episode_reset(self):
        for steps in (4, 8):
            with self.subTest(steps=steps), patch("lerobot.policies.diffusion.modeling_diffusion.DiffusionModel"):
                config = DiffusionConfig(
                    device="cpu", n_action_steps=steps,
                    input_features={STATE: PolicyFeature(FeatureType.STATE, (6,)),
                                    "observation.environment_state": PolicyFeature(FeatureType.ENV, (1,))},
                    output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
                )
                policy = OverlapDiffusionPolicy(config)
                available = min(2 * steps, 15)
                self.assertEqual(policy.diffusion.config.n_action_steps, available)
                first = torch.arange(available * 6, dtype=torch.float32).reshape(1, available, 6)
                second = first + 100
                policy.diffusion.generate_actions.side_effect = [first, second, second]
                obs = {key: torch.zeros(1, *feature.shape) for key, feature in config.input_features.items()}
                def execute_chunk():
                    return torch.stack([policy.select_action(dict(obs)) for _ in range(steps)], dim=1)

                torch.testing.assert_close(execute_chunk(), first[:, :steps])
                expected = second[:, :steps].clone()
                overlap = available - steps
                expected[:, :overlap, :-1] = (first[:, steps:, :-1] + second[:, :overlap, :-1]) / 2
                torch.testing.assert_close(execute_chunk(), expected)
                policy.reset()
                torch.testing.assert_close(execute_chunk(), second[:, :steps])


class CheckpointTests(unittest.TestCase):
    def test_statistics_required_for_inputs_and_actions(self):
        config = DiffusionConfig(
            device="cpu",
            input_features={STATE: PolicyFeature(FeatureType.STATE, (6,))},
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
        )
        bounds = {"min": [0.0] * 6, "max": [1.0] * 6}
        for missing in (STATE, ACTION):
            with self.subTest(missing=missing):
                stats = {key: bounds for key in (STATE, ACTION) if key != missing}
                pre, post = make_diffusion_pre_post_processors(config, stats)
                for pipeline, features in ((pre, config.input_features), (post, config.output_features)):
                    if missing in features:
                        with self.assertRaisesRegex(ValueError, missing):
                            _check_normalization_stats(pipeline, features)
                    else:
                        _check_normalization_stats(pipeline, features)

    def test_checkpoint_path_stays_bound_when_last_advances(self):
        parser = argparse.ArgumentParser()
        add_rollout_arguments(parser, "Diffusion Policy")
        with TemporaryDirectory() as directory:
            checkpoints = Path(directory)
            first = checkpoints / "000002" / "pretrained_model"
            second = checkpoints / "000003" / "pretrained_model"
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            last = checkpoints / "last"
            last.symlink_to(first.parent)
            args = parser.parse_args(["--checkpoint", str(last / "pretrained_model")])
            last.unlink()
            last.symlink_to(second.parent)
            self.assertEqual(args.checkpoint, first.resolve())
