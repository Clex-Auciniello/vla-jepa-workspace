"""Batch SOLO visivi, nessun action / action_is_pad / proprioception."""
from __future__ import annotations

import torch

from vla_jepa_offline.batch_builder import _rgb_to_tensor
from joint_training.dataset import FRONT, GRIPPER


def make_batch(dataset, indices: list[int], device: torch.device) -> dict:
    if not indices:
        raise ValueError("Microbatch vuoto")
    samples = [dataset[i] for i in indices]
    front = _rgb_to_tensor(torch.stack([sample["front"] for sample in samples])).to(device)
    # Solo l'osservazione dell'essere umano non ha gripper camera.
    # Duplichiamo la sua front individualmente, anche in batch eterogenei.
    gripper_images = [sample.get("gripper", sample["front"]) for sample in samples]
    wrist = _rgb_to_tensor(torch.stack(gripper_images)).to(device)
    return {FRONT: front, GRIPPER: wrist, "task": [s["task"] for s in samples]}
