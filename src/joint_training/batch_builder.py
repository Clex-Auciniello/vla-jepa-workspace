"""Collate identico nei due stream; LeRobot preprocessor solo per joint."""
from __future__ import annotations

import torch

from vla_jepa_offline.batch_builder import _rgb_to_tensor
from .dataset import FRONT, GRIPPER


def make_batch(dataset, indices: list[int], device: torch.device) -> dict:
    if not indices:
        raise ValueError("Microbatch vuoto")
    samples = [dataset[i] for i in indices]
    supervision = samples[0]["supervision"]
    if any(s["supervision"] != supervision for s in samples):
        raise ValueError("Non mescolare due supervisioni nello stesso microbatch")
    front = _rgb_to_tensor(torch.stack([s["front"] for s in samples])).to(device)
    # La stessa GPU può ricevere Human e robotici WM-only nel medesimo
    # microbatch: la vista assente viene sostituita dalla front del singolo
    # campione, non dalla front di tutto il batch.
    if all("gripper" in s for s in samples):
        wrist = _rgb_to_tensor(torch.stack([s["gripper"] for s in samples])).to(device)
    elif all("gripper" not in s for s in samples):
        wrist = front
    else:
        wrist = _rgb_to_tensor(torch.stack([
            s["gripper"] if "gripper" in s else s["front"] for s in samples
        ])).to(device)
    # Match the previously tested AH pipeline: robot joints use the raw LeRobot
    # names and its RenameObservationsProcessorStep maps to the checkpoint
    # canonical names; WM-only bypasses processors and uses canonical names.
    image_keys = ("observation.images.front", "observation.images.gripper") if supervision == "joint" else (FRONT, GRIPPER)
    result = {image_keys[0]: front, image_keys[1]: wrist,
              "task": [s["task"] for s in samples]}
    if supervision == "joint":
        result["action"] = torch.stack([s["action"] for s in samples]).to(device)
        result["action_is_pad"] = torch.stack([s["action_is_pad"] for s in samples]).to(device)
    return result


def normalize_joint_batch(batch: dict, preprocessor) -> dict:
    """Riusa il processor LeRobot AH, incluso il rename delle feature front/wrist.

    `action` resta nei valori dataset fino a questa chiamata; MIN_MAX entra qui.
    Per WM-only bypassare il processor (immagini già CHW float [0,1] e
    VISUAL=IDENTITY). La parte modello applica i processor pretrained Qwen/V-JEPA.
    """
    if "action" not in batch:
        raise ValueError("normalize_joint_batch richiede action reali")
    processed = preprocessor(batch)
    if FRONT not in processed or GRIPPER not in processed:
        raise ValueError("Preprocessor LeRobot non ha rinominato front/gripper")
    return processed
