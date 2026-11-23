"""Bootstrap congiunto da checkpoint DROID (nessuna modifica architetturale)."""
from __future__ import annotations

from pathlib import Path
import torch

from .dataset import FRONT, GRIPPER


def load_joint_policy(checkpoint_path: str, local_rank: int):
    """Carica una policy con WM+DiT 7D già compatibili con il checkpoint.

    In caso di checkpoint DROID 8D la conversione delle sole proiezioni
    action->7D è un'operazione distinta: NON viene effettuata silenziosamente.
    Usare un checkpoint DROID adattato a 7D come nei precedenti esperimenti.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import NormalizationMode
    from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
    from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAPolicy

    path = Path(checkpoint_path).expanduser().resolve()
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint senza config.json: {path}")
    cfg = PreTrainedConfig.from_pretrained(str(path))
    if not isinstance(cfg, VLAJEPAConfig):
        raise TypeError(f"Checkpoint non VLA-JEPA: {path}")
    cfg.device = f"cuda:{local_rank}"
    cfg.freeze_qwen = False
    cfg.enable_world_model = True
    cfg.causal_world_model_context = True
    cfg.use_relative_actions = False
    cfg.pre_snap_gripper_action = False
    cfg.binarize_gripper_action = False
    cfg.clip_normalized_actions = False
    cfg.resize_images_to = None  # immagini 224x224 gia preprocessate: nessun resize extra
    cfg.reinit_modules = None  # no silent random reinit
    if getattr(cfg, "use_peft", False):
        raise ValueError("Joint training richiede pesi completi, non LoRA/PEFT")
    cfg.normalization_mapping = {
        "VISUAL": NormalizationMode.IDENTITY,
        "STATE": NormalizationMode.MEAN_STD,  # nessun observation.state nel batch
        "ACTION": NormalizationMode.MIN_MAX,
    }
    if cfg.action_dim != 7 or cfg.chunk_size != 7 or cfg.num_video_frames != 8:
        raise ValueError("Checkpoint DROID deve già avere action_dim=7, chunk_size=7, video_frames=8; "
                         f"attuale: {cfg.action_dim}, {cfg.chunk_size}, {cfg.num_video_frames}. "
                         "Se il DROID originale è 8D occorre prima adattarne le proiezioni 7D.")
    if set(cfg.image_features) != {FRONT, GRIPPER}:
        raise ValueError(f"Feature visive checkpoint inattese: {list(cfg.image_features)}")
    if cfg.num_world_model_views != 2:
        raise ValueError(f"Il checkpoint richiede {cfg.num_world_model_views} viste WM, attese 2")
    # strict=False is necessary for historical extra keys, but MUST NOT silently
    # create a randomly initialized WM when someone supplies an AH-only checkpoint.
    from safetensors import safe_open
    weights_path = path / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Pesi modello mancanti: {weights_path}")
    with safe_open(weights_path, framework="pt", device="cpu") as weights:
        keys = weights.keys()
        for prefix in ("model.qwen.", "model.video_predictor.", "model.action_model."):
            if not any(k.startswith(prefix) for k in keys):
                raise ValueError(f"Checkpoint incompleto, assente modulo {prefix}: {path}")
    policy = VLAJEPAPolicy.from_pretrained(str(path), config=cfg, strict=False)
    policy.to(cfg.device)
    model = policy.model
    if model.video_encoder is None or model.video_predictor is None:
        raise ValueError("World Model non caricato dal checkpoint")
    if not hasattr(model, "_causal_video_embeddings"):
        raise RuntimeError("Il ramo LeRobot importato non contiene il fix causale; aggiornare la codebase")
    model.video_encoder.requires_grad_(False)
    model.qwen.requires_grad_(True)
    model.video_predictor.requires_grad_(True)
    model.action_model.requires_grad_(True)
    # The model's state_encoder may exist due to DROID architecture but receives
    # no state input; freeze to avoid useless optimizer params, not a model change.
    if model.action_model.state_encoder is not None:
        model.action_model.state_encoder.requires_grad_(False)
    qwen_inner = model.qwen.model
    if hasattr(qwen_inner, "gradient_checkpointing_enable"):
        qwen_inner.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    qwen_inner.config.use_cache = False
    assert cfg.causal_world_model_context is True
    return policy


def build_processors(config, action_stats: dict):
    """Riutilizza factory LeRobot già usata nel training AH.

    `crea_processors` riusa il rename che mappa front/gripper alle feature
    canoniche del checkpoint, esattamente come nel precedente training AH.
    """
    from action_head.processors import crea_processors
    return crea_processors(config, action_stats)
