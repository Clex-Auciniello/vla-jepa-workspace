"""Real robot-frame epochs, with one additional observed historical image per view.

ALL training samples/targets and epoch indices are delegated to the existing
E1-E4 ActionDataset. No mixture, no windows, no invented/virtual epochs.
"""
from __future__ import annotations

import numpy as np
import torch

from action_head.dataset import ActionDataset, collate as original_collate
from vla_jepa_offline.batch_builder import _rgb_to_tensor
from vla_jepa_offline.dataset import OfflineWindowDataset


VIDEO_BATCH_KEY = "wm_observed_video"


class ObservedPairActionDataset(ActionDataset):
    """Return exactly the same action sample plus (previous,current) RGB images.

    At timestep zero only, previous=current. No future frames are ever read.
    The parent indexes and task-balanced sampling are unchanged.
    """

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        episode_idx, timestep = self.indici[index]
        episode = self.episodes[episode_idx]
        trajectory = OfflineWindowDataset._cached_episode(episode.path)
        prev_timestep = max(0, timestep - 1)
        prev_obs = trajectory.get(prev_timestep, decompress=False)["obs"]
        # The original sample's image is the authoritative CURRENT observation.
        sample["front_prev"] = torch.from_numpy(
            np.ascontiguousarray(prev_obs["camera_front_image"])
        )
        sample["gripper_prev"] = torch.from_numpy(
            np.ascontiguousarray(prev_obs["camera_gripper_image"])
        )
        return sample


def observed_pair_collate(samples):
    """Reuse the exact current-frame LeRobot batch; supply WM history separately.

    VIDEO_BATCH_KEY: [B, V=2, T=2, C=3, H=224, W=224] RGB float [0,1].
    The LeRobot processor never sees this key (trainer adds it afterwards).
    """
    current = original_collate(samples)
    front_pairs = torch.stack([
        torch.stack((s["front_prev"], s["front"])) for s in samples
    ])
    wrist_pairs = torch.stack([
        torch.stack((s["gripper_prev"], s["gripper"])) for s in samples
    ])
    front = _rgb_to_tensor(front_pairs)
    wrist = _rgb_to_tensor(wrist_pairs)
    current[VIDEO_BATCH_KEY] = torch.stack((front, wrist), dim=1)
    return current
