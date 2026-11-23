"""Test CPU senza Qwen/JEPA, simula un catalogo comune a due supervisioni."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from joint_training.dataset import Episode, MixtureWindowDataset
from wm_mixture_training.dataset import WMVideoDataset
from wm_mixture_training.batch_builder import make_batch
from wm_mixture_training.sampler import WMFullEpochSampler
from wm_mixture_training.trainer import latest_checkpoint, oldest_slot, WM_CHECKPOINT_FORMAT


class FakeTrajectory:
    def __init__(self, n: int, human: bool = False):
        self.n = n
        self.human = human

    def get(self, t, decompress=False):
        assert 0 <= t < self.n
        front = np.full((224, 224, 3), t, dtype=np.uint8)
        obs = {"camera_front_image": front}
        if not self.human:
            obs["camera_gripper_image"] = np.full((224, 224, 3), t + 20, dtype=np.uint8)
        # Verificare che un'action esistente nel PKL NON finisca nel batch WM.
        return {"obs": obs, "action": np.ones(7, dtype=np.float32)}


class WMTests(unittest.TestCase):
    @staticmethod
    def episode(path, source, supervision, policy, n, prompt=None, saved=None):
        return Episode(path, path, source, "train", supervision, 1, n,
                       policy, "window_prompts" if saved else "episode_prompt",
                       prompt, tuple(saved) if saved else None, False)

    def test_combines_all_sources_but_not_episode_boundaries(self):
        a = self.episode("a.pkl", "merged", "joint", "stride_plus_final", 12, "robot")
        b = self.episode("b.pkl", "exploration", "joint", "saved_starts", 13,
                         saved=[(0, "move left"), (5, "move right")])
        c = self.episode("c.pkl", "human", "wm_only", "stride_only", 11, "human")
        d = self.episode("d.pkl", "robotic_wm_plays", "wm_only", "stride_plus_final", 10, "play")
        joint = MixtureWindowDataset([a, b])
        wm = MixtureWindowDataset([c, d])
        dataset = WMVideoDataset(joint, wm)
        # a: 0,4; b: 0,5; c: 0; d: 0,2
        self.assertEqual(len(dataset), 7)
        self.assertEqual(dataset.num_episodes, 4)
        self.assertEqual(dataset.source_counts()["exploration"], 2)
        self.assertEqual(dataset.windows[1].start, 4)
        self.assertEqual(dataset.windows[3].prompt, "move right")
        trajectories = {"a.pkl": FakeTrajectory(12), "b.pkl": FakeTrajectory(13),
                        "c.pkl": FakeTrajectory(11, human=True), "d.pkl": FakeTrajectory(10)}
        with patch.object(MixtureWindowDataset, "_trajectory", side_effect=lambda p: trajectories[p]):
            robot = dataset[0]
            self.assertNotIn("action", robot)
            self.assertEqual(int(robot["front"][0, 0, 0, 0]), 0)
            self.assertIn("gripper", robot)
            batch = make_batch(dataset, [0, 4], torch.device("cpu"))
            self.assertEqual(tuple(batch["observation.images.exterior_1_left"].shape),
                             (2, 8, 3, 224, 224))
            self.assertEqual(set(batch), {"observation.images.exterior_1_left",
                                          "observation.images.exterior_2_left", "task"})
            self.assertTrue(torch.equal(
                batch["observation.images.exterior_1_left"][1],
                batch["observation.images.exterior_2_left"][1]))
            self.assertAlmostEqual(float(batch["observation.images.exterior_1_left"][0, 1, 0, 0, 0]),
                                   1 / 255)

    def test_epoch_full_coverage_and_padding(self):
        sampler = WMFullEpochSampler(103, seed=1000, epoch=0, world_size=4,
                                     batch_size_per_gpu=4, gradient_accumulation_steps=2)
        one = list(sampler)
        self.assertEqual(len(one), 4)
        self.assertEqual(len(one[0]), 32)
        order = [i for group in one for i in group]
        self.assertEqual(set(order), set(range(103)))
        self.assertEqual(len(set(order[:103])), 103)
        self.assertEqual(sampler.padded, 25)
        different = list(WMFullEpochSampler(103, seed=1000, epoch=1, world_size=4,
                          batch_size_per_gpu=4, gradient_accumulation_steps=2))
        self.assertNotEqual(one, different)
        resumed = list(WMFullEpochSampler(103, seed=1000, epoch=0, world_size=4,
                          batch_size_per_gpu=4, gradient_accumulation_steps=2))
        self.assertEqual(one[2:], resumed[2:])

    def test_checkpoint_slots_select_latest_valid(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, seq in (("checkpoint_A", 4), ("checkpoint_B", 5)):
                path = root / name
                (path / "pretrained_model").mkdir(parents=True)
                for rel in ("trainer_state.pt", "pretrained_model/config.json",
                            "pretrained_model/model.safetensors"):
                    (path / rel).write_bytes(b"x")
                (path / "metadata.json").write_text(json.dumps({
                    "format_version": WM_CHECKPOINT_FORMAT,
                    "training_mode": "wm_mixture_only", "sequence": seq}))
            self.assertEqual(latest_checkpoint(root).name, "checkpoint_B")
            self.assertEqual(oldest_slot(root).name, "checkpoint_A")
            (root / "checkpoint_B/metadata.json").unlink()
            self.assertEqual(latest_checkpoint(root).name, "checkpoint_A")
            self.assertEqual(oldest_slot(root).name, "checkpoint_B")


if __name__ == "__main__":
    unittest.main()
