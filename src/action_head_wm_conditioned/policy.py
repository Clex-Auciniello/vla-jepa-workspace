"""Frozen WM + trainable BF16 embodiment vector + existing VLA-JEPA DiT.

No LeRobot source changes. The vanilla LeRobot `.predict_action()` DOES NOT implement
this new conditioning yet; deployment requires the later controller integration.
"""
from __future__ import annotations

import torch
from torch import nn
from safetensors import safe_open

from action_head.dataset import RENAMES
from action_head_embedding.policy import (
    replace_embodiment_during_forward,
    resolve_pretrained_directory,
)
from .dataset import VIDEO_BATCH_KEY


def load_policy_with_frozen_wm(source_path: str, local_rank: int):
    """Load FULL WM-only model; freeze Qwen+V-JEPA2+predictor, train DiT.

    freeze_qwen=False is only a CONFIG CONSTRUCTION detail: setting True in
    VLAJEPAConfig.__post_init__ forcibly disables the World Model. We manually
    freeze Qwen immediately after constructing the full network.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import NormalizationMode
    from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
    from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAPolicy

    path = resolve_pretrained_directory(source_path)
    cfg = PreTrainedConfig.from_pretrained(str(path))
    if not isinstance(cfg, VLAJEPAConfig):
        raise TypeError(f"Expected VLAJEPAConfig, got {type(cfg).__name__}")
    if getattr(cfg, "use_peft", False):
        raise ValueError("Full Qwen weights required; PEFT/LoRA checkpoint is unsupported")
    if (cfg.action_dim, cfg.chunk_size, cfg.num_video_frames) != (7, 7, 8):
        raise ValueError("Expected action_dim=7, chunk_size=7, num_video_frames=8")
    if set(cfg.image_features) != set(RENAMES.values()):
        raise ValueError(f"Unexpected image features: {list(cfg.image_features)}")
    if cfg.num_world_model_views != 2 or cfg.num_action_tokens_per_timestep != 8:
        raise ValueError("Expected 2 WM camera views and 8 Qwen latent action tokens / step")
    if cfg.num_embodied_action_tokens_per_instruction != 32:
        raise ValueError("Expected 32 repeated embodied-action readout positions")
    if cfg.jepa_tubelet_size != 2:
        raise ValueError("This experiment requires V-JEPA2 tubelet_size=2")

    cfg.device = f"cuda:{local_rank}"
    cfg.freeze_qwen = False   # Do NOT let config disable the World Model
    cfg.enable_world_model = True
    cfg.causal_world_model_context = True
    cfg.reinit_modules = None
    cfg.use_relative_actions = False
    cfg.pre_snap_gripper_action = False
    cfg.binarize_gripper_action = False
    cfg.clip_normalized_actions = False
    cfg.resize_images_to = None
    cfg.normalization_mapping = {
        "VISUAL": NormalizationMode.IDENTITY,
        "STATE": NormalizationMode.MEAN_STD,
        "ACTION": NormalizationMode.MIN_MAX,
    }
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
        keys = weights.keys()
        for prefix in ("model.qwen.", "model.action_model.", "model.video_predictor."):
            if not any(key.startswith(prefix) for key in keys):
                raise ValueError(f"Source checkpoint missing {prefix}: {path}")

    policy = VLAJEPAPolicy.from_pretrained(str(path), config=cfg, strict=False)
    policy.to(cfg.device)
    policy.requires_grad_(False)
    head = policy.model.action_model
    head.requires_grad_(True)
    if head.state_encoder is not None:
        head.state_encoder.requires_grad_(False)
    model = policy.model
    if model.video_encoder is None or model.video_predictor is None or model.video_processor is None:
        raise RuntimeError("V-JEPA2 + World Predictor must be instantiated")
    if model.video_encoder.config.tubelet_size != 2:
        raise ValueError("Loaded V-JEPA2 encoder does not have tubelet_size=2")
    if not hasattr(model, "_merge_views") or not hasattr(model, "_encode_qwen"):
        raise RuntimeError("The installed LeRobot VLA-JEPA is missing required original helpers")
    if policy.model.qwen.model.get_input_embeddings().weight.dtype != torch.bfloat16:
        raise TypeError("Qwen embedding row must be BF16, as in the previous experiment")
    return policy


class WMPredictiveFlowMatchingLoss(nn.Module):
    """DDP module owns frozen policy + ONE trainable BF16 token parameter.

    The predicted WM state is used as read-only conditioning. Its predictor and
    visual encoder execute under no_grad; Qwen remains differentiable w.r.t.
    the substitute embodiment embedding, never w.r.t. Qwen's frozen weights.
    """

    def __init__(self, policy: nn.Module, *, gradient_checkpointing: bool = True):
        super().__init__()
        self.policy = policy
        self.token_id = int(policy.model.embodied_action_token_id)
        row = self._embedding_table().weight[self.token_id]
        if row.dtype != torch.bfloat16:
            raise TypeError(f"Requested BF16 embodiment, actual dtype {row.dtype}")
        self.embodied_embedding = nn.Parameter(row.detach().clone())
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.smoke_diagnostics: dict | None = None
        if self.gradient_checkpointing:
            qwen = policy.model.qwen.model
            qwen.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            qwen.config.use_cache = False

    def _embedding_table(self):
        return self.policy.model.qwen.model.get_input_embeddings()

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen V-JEPA2 / predictor never apply dropout. Qwen train mode is
        # needed for HF gradient checkpointing (not for its frozen weights).
        self.policy.model.video_encoder.eval()
        self.policy.model.video_predictor.eval()
        if not mode or not self.gradient_checkpointing:
            self.policy.model.qwen.eval()
        return self

    @torch.no_grad()
    def predict_s1(self, observed_video: torch.Tensor, qwen_action_tokens: torch.Tensor):
        """One-step causally observed world prediction.

        observed_video [B,2 views,2 REAL frames,3,224,224] -> S0 [B,256,2048]
        Qwen latent action readouts [:, :8, :] + S0 -> S1_hat [B,256,2048].
        Only existing/observed images enter V-JEPA2 (never a future frame).
        """
        model = self.policy.model
        b, v, t, channels, height, width = observed_video.shape
        if v != 2 or t != 2 or channels != 3:
            raise ValueError(f"Expected [B,2,2,3,H,W], got {tuple(observed_video.shape)}")
        flat = observed_video.reshape(b * v, t, channels, height, width)
        pixels = model.video_processor(
            videos=list(flat), return_tensors="pt", device=model.video_encoder.device,
            do_rescale=False,
        )["pixel_values_videos"]
        features = model.video_encoder.get_vision_features(pixel_values_videos=pixels)
        s0 = model._merge_views(features, b, v)
        n_action = int(model.config.num_action_tokens_per_timestep)
        s1_hat = model.video_predictor(s0.float(), qwen_action_tokens[:, :n_action].float())
        return s1_hat

    def build_conditioning(self, native_inputs: dict, observed_video: torch.Tensor):
        """Qwen readouts with BF16 hook, plus read-only future WM latents."""
        model = self.policy.model
        with replace_embodiment_during_forward(
            self._embedding_table(), self.token_id, self.embodied_embedding,
            self.smoke_diagnostics,
        ):
            z_embodiment, z_action = model._encode_qwen(
                native_inputs["images"], native_inputs["instructions"],
                need_action_tokens=True,
            )
        # No gradient into Qwen action-token stream, V-JEPA2 or World Predictor.
        with torch.no_grad():
            predicted = self.predict_s1(observed_video, z_action.detach())
        return torch.cat((z_embodiment, predicted.to(z_embodiment.dtype)), dim=1)

    def forward(self, batch: dict[str, torch.Tensor]):
        # Important: training=False prevents VLAJEPAPolicy from building its
        # original 8-frame WM target from the two CURRENT camera images.
        native = self.policy._prepare_model_inputs(batch, training=False)
        conditioning = self.build_conditioning(native, batch[VIDEO_BATCH_KEY])
        return self.policy.model._action_loss(
            conditioning, native["actions"], native.get("state"),
            native.get("action_is_pad"), reduction="none",
        )

    @torch.no_grad()
    def synchronize_export_embedding(self):
        """Export a standard LeRobot policy with only its original BF16 row updated."""
        self._embedding_table().weight[self.token_id].copy_(self.embodied_embedding)

    @torch.no_grad()
    def restore_trainable_embedding(self, value: torch.Tensor):
        if value.shape != self.embodied_embedding.shape or value.dtype != torch.bfloat16:
            raise ValueError("Invalid BF16 embodiment vector in trainer_state.pt")
        self.embodied_embedding.copy_(value.to(self.embodied_embedding.device))
