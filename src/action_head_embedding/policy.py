"""BF16 embodiment embedding adaptation, without changing LeRobot's source code.

The frozen Qwen input-embedding row is replaced *during forward* by a single
learnable BF16 vector. All 32 appearances of <|embodied_action|> share that
vector. The original (frozen) transformer processes the resulting input and
its 32 contextualized readouts condition the unchanged DiT action head.

Only the standard policy is exported: the learned row is copied back into
Qwen's input-embedding table immediately before save_pretrained().
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open



def resolve_pretrained_directory(path: str | Path) -> Path:
    """Accept either a LeRobot directory or a WM-only checkpoint_A/B slot."""
    directory = Path(path).expanduser().resolve()
    if (directory / 'config.json').is_file() and (directory / 'model.safetensors').is_file():
        return directory
    nested = directory / 'pretrained_model'
    if (nested / 'config.json').is_file() and (nested / 'model.safetensors').is_file():
        return nested
    raise FileNotFoundError(
        f'Cannot find config.json and model.safetensors in {directory} '
        f'or {nested}. A WM-only slot must contain pretrained_model/.'
    )


def load_frozen_wm_policy(pretrained_path: str | Path, local_rank: int, *,
                          from_stage2: bool = False):
    """Load Qwen + 7D DiT; omit WM forward without reinitializing the head.

    The input checkpoint retains video_predictor weights. Setting
    enable_world_model=False at construction time intentionally omits that
    unused module; strict=False is required for these *extra* state keys.
    """
    from action_head.dataset import RENAMES
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import NormalizationMode
    from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
    from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAPolicy

    path = resolve_pretrained_directory(pretrained_path)
    cfg = PreTrainedConfig.from_pretrained(str(path))
    if not isinstance(cfg, VLAJEPAConfig):
        raise TypeError(f'Expected VLAJEPAConfig, found {type(cfg).__name__}')
    if getattr(cfg, 'use_peft', False):
        raise ValueError('Full Qwen weights required; PEFT/LoRA checkpoint unsupported.')
    if cfg.action_dim != 7 or cfg.chunk_size != 7 or set(cfg.image_features) != set(RENAMES.values()):
        raise ValueError('Expected a two-camera 224x224, 7D, 7-step checkpoint.')
    cfg.device = f'cuda:{local_rank}'
    cfg.freeze_qwen = True
    cfg.enable_world_model = False
    cfg.reinit_modules = None
    cfg.use_relative_actions = False
    cfg.pre_snap_gripper_action = False
    cfg.binarize_gripper_action = False
    cfg.clip_normalized_actions = False
    cfg.normalization_mapping = {
        'VISUAL': NormalizationMode.IDENTITY,
        'STATE': NormalizationMode.MEAN_STD,
        'ACTION': NormalizationMode.MIN_MAX,
    }
    weights_path = path / 'model.safetensors'
    with safe_open(weights_path, framework='pt', device='cpu') as weights:
        keys = weights.keys()
        prefixes = ('model.qwen.', 'model.action_model.')
        if not from_stage2:
            prefixes += ('model.video_predictor.',)
        for prefix in prefixes:
            if not any(k.startswith(prefix) for k in keys):
                raise ValueError(f'Missing {prefix} in source WM-only checkpoint: {weights_path}')

    policy = VLAJEPAPolicy.from_pretrained(str(path), config=cfg, strict=False)
    policy.to(cfg.device)
    policy.requires_grad_(False)
    head = policy.model.action_model
    head.requires_grad_(True)
    if head.state_encoder is not None:
        head.state_encoder.requires_grad_(False)
    if policy.model.video_predictor is not None or policy.model.video_encoder is not None:
        raise RuntimeError('Action-head stage must not instantiate V-JEPA/World Predictor.')
    return policy


@contextmanager
def replace_embodiment_during_forward(embedding_module: nn.Module, token_id: int,
                                       trainable_vector: torch.Tensor,
                                       diagnostics: dict | None = None):
    """Replace one vocabulary row *functionally*, leaving Qwen's weights frozen.

    The hook uses torch.where (not a modification of output in-place), keeping
    the autograd route from the DiT loss back to trainable_vector intact.
    Removing the hook after forward does not erase that autograd graph.
    """
    def hook(_module, inputs, output):
        ids = inputs[0]
        mask = ids.eq(token_id)
        if diagnostics is not None:
            diagnostics['calls'] = diagnostics.get('calls', 0) + 1
            diagnostics['matches'] = diagnostics.get('matches', 0) + int(mask.sum().item())
        # Use the tensor's own dtype, BF16 in the requested setup.
        vector = trainable_vector.to(dtype=output.dtype, device=output.device)
        return torch.where(mask.unsqueeze(-1), vector, output)

    handle = embedding_module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


class EmbodimentFlowMatchingLoss(nn.Module):
    """DDP root owns both the standard LeRobot policy and the extra BF16 Parameter.

    The Parameter is *not* attached to the exported policy. This avoids any
    unexpected tensor key in LeRobot's normal model.safetensors or controller.
    """
    def __init__(self, policy: nn.Module, *, gradient_checkpointing: bool = True):
        super().__init__()
        self.policy = policy
        self.token_id = int(policy.model.embodied_action_token_id)
        table = policy.model.qwen.model.get_input_embeddings()
        row = table.weight[self.token_id]
        if row.dtype != torch.bfloat16:
            raise TypeError(f'The requested BF16 Qwen embodiment row is {row.dtype}')
        self.embodied_embedding = nn.Parameter(row.detach().clone())
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.smoke_diagnostics: dict | None = None
        if self.gradient_checkpointing:
            qwen = policy.model.qwen.model
            qwen.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False}
            )
            qwen.config.use_cache = False

    def _embedding_table(self):
        return self.policy.model.qwen.model.get_input_embeddings()

    def train(self, mode: bool = True):
        super().train(mode)
        # HF gradient checkpointing applies to the transformer in training mode.
        # With requires_grad=False on all Qwen weights, this does not train Qwen.
        # In validation, eval() disables dropout and checkpointing.
        if not mode or not self.gradient_checkpointing:
            self.policy.model.qwen.eval()
        return self

    def forward(self, batch: dict[str, torch.Tensor]):
        with replace_embodiment_during_forward(
            self._embedding_table(), self.token_id,
            self.embodied_embedding, self.smoke_diagnostics
        ):
            losses, _ = self.policy(batch, reduction='none')
        return losses

    @torch.no_grad()
    def synchronize_export_embedding(self):
        """Update only the original BF16 row; do NOT attach trainable extras."""
        table = self._embedding_table()
        table.weight[self.token_id].copy_(self.embodied_embedding)

    @torch.no_grad()
    def restore_trainable_embedding(self, value: torch.Tensor):
        if value.shape != self.embodied_embedding.shape or value.dtype != torch.bfloat16:
            raise ValueError('Invalid BF16 embodiment vector in trainer_state.pt')
        self.embodied_embedding.copy_(value.to(self.embodied_embedding.device))
