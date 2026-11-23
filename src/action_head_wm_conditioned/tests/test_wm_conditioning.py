"""CPU-only, deterministic tests; no pretrained weights or GPU required.

Run from workspace root (with existing packages installed):
python -m unittest discover -s src/action_head_wm_conditioned/tests -v
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from action_head_wm_conditioned.dataset import (
    ObservedPairActionDataset, VIDEO_BATCH_KEY, observed_pair_collate,
)
from action_head_wm_conditioned.policy import WMPredictiveFlowMatchingLoss


class FakeTraj:
    def __init__(self, steps=3):
        self.steps = steps
        self.accessed = []

    def get(self, t, decompress=False):
        assert 0 <= t < self.steps, f"Attempt to read outside episode: {t}"
        self.accessed.append(t)
        front = np.full((224, 224, 3), t + 1, dtype=np.uint8)
        gripper = np.full((224, 224, 3), 10 + t, dtype=np.uint8)
        action = np.zeros(7, dtype=np.float32)
        return {"obs": {"camera_front_image": front, "camera_gripper_image": gripper},
                "action": action}


class DatasetTests(unittest.TestCase):
    def test_observed_history_is_strictly_past_and_current(self):
        traj = FakeTraj()
        ep = SimpleNamespace(path="task_01/traj000.pkl", task="pick blue cube", task_id=1, frames=3)
        with patch("action_head.dataset.OfflineWindowDataset._cached_episode", return_value=traj):
            ds = ObservedPairActionDataset([ep])
            sample0 = ds[0]
            self.assertEqual(traj.accessed, [0, 0, 1, 2, 0])  # current obs, target actions, historical obs
            self.assertTrue(torch.equal(sample0["front_prev"], sample0["front"]))
            traj.accessed.clear()
            sample1 = ds[1]
            # Parent action target uses t..t+6; HISTORY reads just max(0,t-1).
            self.assertEqual(traj.accessed, [1, 1, 2, 0])
            self.assertEqual(int(sample1["front_prev"][0, 0, 0]), 1)
            self.assertEqual(int(sample1["front"][0, 0, 0]), 2)
            batch = observed_pair_collate([sample0, sample1])
        video = batch[VIDEO_BATCH_KEY]
        self.assertEqual(tuple(video.shape), (2, 2, 2, 3, 224, 224))
        self.assertEqual(video.dtype, torch.float32)
        self.assertAlmostEqual(float(video[1, 0, 0, 0, 0, 0]), 1/255)
        self.assertAlmostEqual(float(video[1, 0, 1, 0, 0, 0]), 2/255)
        self.assertEqual(tuple(batch["action"].shape), (2, 7, 7))
        self.assertEqual(tuple(batch["action_is_pad"].shape), (2, 7))
        self.assertEqual(bool(batch["action_is_pad"][1, 1]), False)
        self.assertEqual(bool(batch["action_is_pad"][1, 2]), True)


class FakeQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(20, 16, dtype=torch.bfloat16)
        self.frozen_layer = nn.Linear(16, 16, dtype=torch.bfloat16)
        self.config = SimpleNamespace(use_cache=True)

    def get_input_embeddings(self):
        return self.emb

    def gradient_checkpointing_enable(self, **kwargs):
        pass


class FakeVisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.device = torch.device("cpu")

    def get_vision_features(self, pixel_values_videos):
        b = pixel_values_videos.shape[0]
        means = pixel_values_videos.float().mean(dim=(1, 2, 3, 4))
        return means[:, None, None].expand(b, 256, 8)


class FakeVideoProcessor:
    def __call__(self, videos, **kwargs):
        return {"pixel_values_videos": torch.stack(videos)}


class FakePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 16)

    def forward(self, frames, tokens):
        assert tokens.shape[1] == 8
        return self.linear(frames) + tokens.mean(dim=1, keepdim=True).float()


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.qwen = nn.Module()
        self.qwen.model = FakeQwen()
        self.action_model = nn.Linear(16, 7)
        self.video_encoder = FakeVisualEncoder()
        self.video_processor = FakeVideoProcessor()
        self.video_predictor = FakePredictor()
        self.embodied_action_token_id = 7
        self.config = SimpleNamespace(num_action_tokens_per_timestep=8)

    def _encode_qwen(self, images, instructions, *, need_action_tokens):
        b = len(images)
        ids = torch.tensor([[2] * 24 + [7] * 32] * b, dtype=torch.long)
        hidden = self.qwen.model.frozen_layer(self.qwen.model.emb(ids))
        return hidden[:, 24:], hidden[:, :24]

    @staticmethod
    def _merge_views(embeddings, b, v):
        n, h = embeddings.shape[1:]
        return embeddings.reshape(b, v, n, h).permute(0, 2, 1, 3).reshape(b, n, v*h)

    def _action_loss(self, conditioning, actions, state, pad, reduction):
        prediction = self.action_model(conditioning[:, :32].float()).mean(dim=1)
        # Force WM condition to contribute to loss while keeping it read-only.
        prediction = prediction + conditioning[:, 32:].float().mean(dim=(1, 2))[:, None] * 0.1
        return (prediction - actions[:, 0]).square().mean(dim=1)


class FakePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FakeModel()
        self.model.requires_grad_(False)
        self.model.action_model.requires_grad_(True)

    def _prepare_model_inputs(self, batch, training=False):
        assert training is False
        return {"images": [[torch.empty(3,224,224)]*2 for _ in range(batch[VIDEO_BATCH_KEY].shape[0])],
                "instructions": ["go"] * batch[VIDEO_BATCH_KEY].shape[0],
                "actions": batch["action"], "action_is_pad": batch["action_is_pad"]}


class ForwardTests(unittest.TestCase):
    def test_bf16_embedding_gradient_and_frozen_world_model(self):
        torch.manual_seed(5)
        policy = FakePolicy()
        wrapper = WMPredictiveFlowMatchingLoss(policy, gradient_checkpointing=False)
        video = torch.rand(2, 2, 2, 3, 8, 8)
        actions = torch.zeros(2, 7, 7)
        batch = {VIDEO_BATCH_KEY: video, "action": actions,
                 "action_is_pad": torch.zeros(2, 7, dtype=torch.bool)}
        original = policy.model.qwen.model.emb.weight.detach().clone()
        cond = wrapper.build_conditioning(policy._prepare_model_inputs(batch), video)
        self.assertEqual(tuple(cond.shape), (2, 288, 16))
        # Slicing a concatenated tensor still has requires_grad=True as a view,
        # even though only the Qwen half contributes to the gradient.
        frozen_predicted = wrapper.predict_s1(video, torch.zeros(2, 24, 16))
        self.assertFalse(frozen_predicted.requires_grad)
        self.assertTrue(cond[:, :32].requires_grad)
        loss = wrapper(batch).mean()
        loss.backward()
        self.assertIsNotNone(wrapper.embodied_embedding.grad)
        self.assertGreater(float(wrapper.embodied_embedding.grad.float().norm()), 0)
        self.assertTrue(all(p.grad is None for p in policy.model.qwen.parameters()))
        self.assertTrue(all(p.grad is None for p in policy.model.video_encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in policy.model.video_predictor.parameters()))
        self.assertTrue(torch.equal(original, policy.model.qwen.model.emb.weight))
        wrapper.synchronize_export_embedding()
        self.assertTrue(torch.equal(wrapper.embodied_embedding,
                                    policy.model.qwen.model.emb.weight[7]))
        self.assertTrue(torch.equal(original[:7], policy.model.qwen.model.emb.weight[:7]))

    def test_wm_prediction_uses_only_first_eight_qwen_action_tokens(self):
        torch.manual_seed(4)
        wrapper = WMPredictiveFlowMatchingLoss(FakePolicy(), gradient_checkpointing=False)
        video = torch.rand(1,2,2,3,8,8)
        tokens = torch.randn(1,24,16)
        out1 = wrapper.predict_s1(video, tokens)
        changed = tokens.clone()
        changed[:, 8:] += 500
        out2 = wrapper.predict_s1(video, changed)
        self.assertEqual(tuple(out1.shape), (1,256,16))
        self.assertTrue(torch.equal(out1, out2))


if __name__ == "__main__":
    unittest.main()
