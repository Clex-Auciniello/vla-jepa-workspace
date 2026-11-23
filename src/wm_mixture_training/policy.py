"""Bootstrap invariato da DROID; congela l'AH dopo il caricamento robusto."""
from __future__ import annotations

from joint_training.policy import load_joint_policy


def load_wm_policy(checkpoint_path: str, local_rank: int):
    # Riutilizza tutti i controlli del joint training: checkpoint DROID 7D,
    # due viste, V-JEPA2 presente, fix causale presente, no PEFT/no reinit.
    policy = load_joint_policy(checkpoint_path, local_rank)
    model = policy.model
    model.action_model.requires_grad_(False)
    model.video_encoder.requires_grad_(False)
    model.qwen.requires_grad_(True)
    model.video_predictor.requires_grad_(True)
    policy.config.causal_world_model_context = True
    return policy
