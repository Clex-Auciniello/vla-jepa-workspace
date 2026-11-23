"""Test CPU su manifest/PKL fittizi, senza scaricare Qwen o V-JEPA2."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from joint_training.dataset import load_splits, window_starts
from joint_training.batch_builder import make_batch
from joint_training.sampler import JointEpochSampler


class FakeTrajectory:
    def __init__(self, n, *, human=False, rollout=False):
        self.rows = []
        for t in range(n):
            pixel = np.full((224, 224, 3), t, dtype=np.uint8)
            obs = {"camera_front_image": pixel}
            if not human:
                obs["camera_gripper_image"] = np.full((224, 224, 3), t + 10, dtype=np.uint8)
            action = np.zeros(7, np.float32)
            action[0] = t + 1
            if rollout and t == n - 2:
                action = np.zeros(7, np.float32)  # vecchia action terminale
            if t == n - 1:
                action = np.zeros(7, np.float32)
            self.rows.append({"obs": obs, "action": action})

    def __len__(self):
        return len(self.rows)

    def get(self, t, decompress=False):
        return self.rows[t]


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'metadata').mkdir()
        self.records = []
        self.payloads = {}

    def tearDown(self):
        self.temp.cleanup()

    def add(self, path, source, supervision, split, n, window_policy,
            prompt_mode, *, task_id=None, extended=False, saved=None):
        dest = self.root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'fake pkl')
        payload = {"traj": FakeTrajectory(n, human=(source == 'human'), rollout=extended)}
        if prompt_mode == 'language_instruction':
            payload['language_instruction'] = 'Pick the green cube.'
        elif prompt_mode == 'episode_prompt':
            payload['episode_prompt'] = 'Move the gripper.'
        elif prompt_mode == 'window_prompts':
            payload['window_prompts'] = [{'start': s, 'prompt': p} for s, p in saved]
        self.payloads[str(dest)] = payload
        self.records.append({"relative_path": path, "source": source,
                             "split": split, "supervision": supervision,
                             "has_action_supervision": supervision == 'joint',
                             "num_frames": n, "window_size": 8, "stride": 5,
                             "window_policy": window_policy,
                             "prompt_mode": prompt_mode, "task_id": task_id,
                             "synthetic_terminal_extension": extended})

    def setup_manifest(self):
        (self.root / 'metadata/manifest.jsonl').write_text(
            ''.join(json.dumps(r) + '\n' for r in self.records))
        (self.root / 'metadata/action_stats.json').write_text(json.dumps({
            'normalization': 'MIN_MAX', 'action_shape': [7],
            'min': [-1.] * 7, 'max': [20.] * 7,
            'mean': [0.] * 7, 'std': [1.] * 7}))
        (self.root / 'metadata/task_prompts.json').write_text(json.dumps({'01':'Place in bin 2.'}))
        (self.root / 'metadata/splits.json').write_text(json.dumps({}))

    def test_window_policies(self):
        self.assertEqual(window_starts(52, window_size=8, stride=5,
                                       policy='stride_plus_final'),
                         [0,5,10,15,20,25,30,35,40,44])
        self.assertEqual(window_starts(47, window_size=8, stride=5,
                                       policy='saved_starts',
                                       saved=((0,'a'),(5,'b'),(35,'c'))), [0,5,35])
        self.assertEqual(window_starts(52, window_size=8, stride=5,
                                       policy='stride_only'), [0,5,10,15,20,25,30,35,40])

    def test_manifest_dataset_and_last_open(self):
        self.add('robot_joint/task_01/cod__traj_000.pkl', 'cod', 'joint', 'train',
                 10, 'stride_plus_final', 'task_mapping', task_id=1, extended=True)
        self.add('robot_joint/exploration/E00001.pkl', 'exploration', 'joint', 'train',
                 13, 'saved_starts', 'window_prompts', saved=[(0,'a'),(5,'b')])
        self.add('wm_only/human/task_01/human_000.pkl','human','wm_only','train',
                 10,'stride_only','language_instruction',task_id=1)
        self.add('wm_only/robotic/plays/P00001.pkl','robotic_wm_plays','wm_only','train',
                 12,'stride_plus_final','episode_prompt')
        self.add('robot_joint/task_01/merged__scripted.pkl','merged','joint','validation',
                 10,'stride_plus_final','language_instruction',task_id=1)
        self.add('robot_joint/task_00/cod__traj_001.pkl','cod','joint','ood_test',
                 10,'stride_plus_final','task_mapping',task_id=0, extended=True)
        self.setup_manifest()
        with patch('joint_training.dataset._open_episode', side_effect=lambda path: self.payloads[path]):
            joint, wm, val, stats, fingerprint = load_splits(self.root)
            self.assertEqual(len(joint), 4)  # 2 rollout + 2 saved starts
            self.assertEqual(len(val), 2)
            self.assertEqual(len(wm), 3)  # human 1 + plays 2
            self.assertTrue(fingerprint)
            joint_sample = joint[1]
            self.assertEqual(joint_sample['start'], 2)
            self.assertEqual(joint_sample['task'], 'Place in bin 2.')
            self.assertEqual(joint_sample['action'].shape, (7,7))
            self.assertTrue(torch.equal(joint_sample['action'][-1], torch.zeros(7)))
            self.assertEqual(int(joint_sample['front'][-1,0,0,0]), 9)
            self.assertFalse(joint_sample['action_is_pad'].any())
            # None of the OOD paths are present in joint and validation.
            self.assertTrue(all(ep.task_id != 0 for ep in joint.episodes + val.episodes))
            batch = make_batch(joint, [0, 1], torch.device('cpu'))
            self.assertEqual(batch['action'].shape, (2, 7, 7))
            self.assertEqual(batch['observation.images.front'].shape, (2,8,3,224,224))
            self.assertTrue(torch.allclose(batch['observation.images.front'][0,0,0,0,0],
                                           torch.tensor(0.)))
            mixed_wm = make_batch(wm, [0, 1], torch.device('cpu'))
            self.assertNotIn('action', mixed_wm)

    def test_sampler_full_epoch_deterministic_and_shuffled(self):
        class Dummy:
            def __init__(self, n):
                self.by_source = {'a': list(range(n // 2)),
                                  'b': list(range(n // 2, n))}
                self.n = n
            def __len__(self):
                return self.n
        joint, wm = Dummy(40), Dummy(40)
        opts = dict(seed=1000, world_size=4, batch_size_per_gpu=2,
                    joint_microbatches=1, wm_microbatches=1)
        sampler = JointEpochSampler(joint, wm, epoch=0, **opts)
        self.assertEqual(len(sampler), 5)  # 40 finestre / 8 globali
        first = list(sampler)
        second = list(JointEpochSampler(joint, wm, epoch=0, **opts))
        third = list(JointEpochSampler(joint, wm, epoch=1, **opts))
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        all_joint = [i for ji, _ in first for i in ji]
        all_wm = [i for _, wi in first for i in wi]
        self.assertEqual(sorted(all_joint), list(range(40)))
        self.assertEqual(sorted(all_wm), list(range(40)))
        for ji, wi in first:
            self.assertEqual(len(ji), 8)
            self.assertEqual(len(wi), 8)
            self.assertEqual(len(set(ji)), 8)
            self.assertEqual(len(set(wi)), 8)

    def test_sampler_streams_unequal_full_coverage_no_early_repeat(self):
        class Dummy:
            def __init__(self, n):
                self.n = n
            def __len__(self):
                return self.n
        opts = dict(seed=1000, epoch=5, world_size=4,
                    batch_size_per_gpu=2, joint_microbatches=1, wm_microbatches=1)
        sampler = JointEpochSampler(Dummy(23), Dummy(7), **opts)
        self.assertEqual(len(sampler), 3)  # max(ceil(23/8),ceil(7/8))
        output = list(sampler)
        joint_indices = [i for ji, _ in output for i in ji]
        wm_indices = [i for _, wi in output for i in wi]
        self.assertEqual(set(joint_indices), set(range(23)))
        self.assertEqual(len(set(joint_indices[:23])), 23)
        self.assertEqual(set(wm_indices), set(range(7)))
        self.assertEqual(len(set(wm_indices[:7])), 7)
        self.assertEqual(len(joint_indices), 24)
        self.assertEqual(len(wm_indices), 24)
        # Resume da offset=2: stesso ordine per tutti gli step successivi.
        resumed = list(JointEpochSampler(Dummy(23), Dummy(7), **opts))[2:]
        self.assertEqual(output[2:], resumed)

    def test_sampler_shorter_joint_stream_recycled(self):
        class Dummy:
            def __init__(self, n): self.n = n
            def __len__(self): return self.n
        sampler = JointEpochSampler(Dummy(9), Dummy(51), seed=1000, epoch=0,
                                    world_size=4, batch_size_per_gpu=2,
                                    joint_microbatches=1, wm_microbatches=1)
        self.assertEqual(len(sampler), 7)
        result = list(sampler)
        self.assertEqual(set(i for a, _ in result for i in a), set(range(9)))
        self.assertEqual(set(i for _, b in result for i in b), set(range(51)))
        self.assertEqual(len(set(i for a, _ in result[:1] for i in a)), 8)


if __name__ == '__main__':
    unittest.main()
