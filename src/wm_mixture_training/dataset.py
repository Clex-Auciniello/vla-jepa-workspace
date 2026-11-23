"""Vista SOLTANTO VIDEO del catalogo Mixture del package joint_training.

Riutilizza parsing/manifest/split/prompt/window_policy di joint_training senza
caricare le action. Ogni Window appartiene a un solo episodio; nessun mixing
fra PKL. Il dataset WM combina gli episodi robot_joint e wm_only, ignorando
esclusivamente la loro differenza di supervisione originaria.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from joint_training.dataset import MixtureWindowDataset, load_splits


@dataclass(frozen=True)
class VideoWindow:
    episode: object
    start: int
    prompt: str


class WMVideoDataset(Dataset):
    def __init__(self, *datasets: MixtureWindowDataset):
        self.windows: list[VideoWindow] = []
        self.source_windows = Counter()
        self.source_episodes = Counter()
        self.num_episodes = 0
        self.episode_paths: set[str] = set()
        for dataset in datasets:
            for episode in dataset.episodes:
                if episode.path in self.episode_paths:
                    raise ValueError(f"Episodio duplicato fra stream: {episode.path}")
                self.episode_paths.add(episode.path)
                self.source_episodes[episode.source] += 1
                self.num_episodes += 1
            for window in dataset.windows:
                episode = dataset.episodes[window.episode_index]
                self.windows.append(VideoWindow(episode, window.start, window.prompt))
                self.source_windows[episode.source] += 1
        if not self.windows:
            raise ValueError("Dataset World Model senza finestre")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        window = self.windows[index]
        episode = window.episode
        # Riutilizziamo la cache di caricamento del vecchio dataloader.
        traj = MixtureWindowDataset._trajectory(episode.path)
        observations = [traj.get(t, decompress=False)["obs"]
                        for t in range(window.start, window.start + 8)]
        front = np.ascontiguousarray(np.stack(
            [obs["camera_front_image"] for obs in observations]
        ))
        if front.dtype != np.uint8 or front.shape != (8, 224, 224, 3):
            raise ValueError(f"Front non RGB uint8 8x224x224: {episode.path}: {front.shape}")
        result = {"front": torch.from_numpy(front), "task": window.prompt,
                  "source": episode.source, "path": episode.relative_path,
                  "start": window.start, "task_id": episode.task_id}
        if episode.source != "human":
            gripper = np.ascontiguousarray(np.stack(
                [obs["camera_gripper_image"] for obs in observations]
            ))
            if gripper.dtype != np.uint8 or gripper.shape != (8, 224, 224, 3):
                raise ValueError(f"Gripper non RGB uint8 8x224x224: {episode.path}: {gripper.shape}")
            result["gripper"] = torch.from_numpy(gripper)
        return result

    def source_counts(self):
        return dict(sorted(self.source_windows.items()))


def load_wm_mixture(dataset_root: str | Path, *, window_size: int = 8,
                    stride: int = 5, action_horizon: int = 7):
    """Restituisce (train_video, validation_video, fingerprint, source_stats).

    Il loader comune verifica i 4 task OOD, gli split, i prompt, il manifest e
    le lunghezze degli episodi. Le statistiche action sono lette soltanto per
    l'integrità del manifest: non vengono applicate né caricate nel batch.
    """
    joint, wm_only, validation, _action_stats, fingerprint = load_splits(
        dataset_root, window_size=window_size, stride=stride,
        action_horizon=action_horizon)
    training = WMVideoDataset(joint, wm_only)
    val = WMVideoDataset(validation)
    if training.episode_paths & val.episode_paths:
        raise ValueError("Leakage: episodio presente sia in train sia in validation")
    report = {"train_joint_origins": dict(joint.source_counts()),
              "train_wm_only_origins": dict(wm_only.source_counts())}
    return training, val, fingerprint, report
