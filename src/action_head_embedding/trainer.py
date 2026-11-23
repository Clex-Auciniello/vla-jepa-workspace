"""DDP action-head trainer, reusing E1-E4 dataset/sampling/pre-postprocessing.

Only the resume and export logic is extended for the BF16 embodiment vector.
Smoke diagnostics are completely absent from normal optimizer steps.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP

from vla_jepa_offline.dataset import TRAIN_TASKS
from vla_jepa_offline.trainer import _rng_state, _restore_rng
from action_head.dataset import ActionDataset, collate
from action_head.processors import esporta
from .policy import EmbodimentFlowMatchingLoss

CHECKPOINT_FORMAT = 1


def valid_slots(root: Path):
    valid = []
    for name in ('checkpoint_A', 'checkpoint_B'):
        directory = root / name
        needed = ('metadata.json', 'trainer_state.pt',
                  'pretrained_model/config.json', 'pretrained_model/model.safetensors')
        if not all((directory / name).is_file() for name in needed):
            continue
        try:
            metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
            if metadata.get('format_version') == CHECKPOINT_FORMAT and metadata.get('stage') == 'action_head_embedding':
                valid.append((int(metadata['sequence']), directory))
        except (ValueError, KeyError, TypeError):
            continue
    return valid


def ultimo_checkpoint(root):
    return max(valid_slots(Path(root)), default=(0, None))[1]


def _next_slot(root):
    valid = valid_slots(root)
    good = {path for _, path in valid}
    for name in ('checkpoint_A', 'checkpoint_B'):
        target = root / name
        if target not in good:
            return target
    return min(valid)[1]


class Trainer:
    def __init__(self, cfg, policy, pre, post, train, val, stats, rank, local_rank,
                 world_size, *, smoke=False, latest=None):
        self.cfg, self.rank, self.world_size = cfg, rank, world_size
        self.device = torch.device('cuda', local_rank)
        self.pre, self.post, self.stats = pre, post, stats
        self.root = Path(cfg['output_root']) / ('smoke' if smoke else '')
        self.root.mkdir(parents=True, exist_ok=True)
        self.epoch_start = self.step = self.sequence = 0
        self.train_set = ActionDataset(train)
        self.val_set = ActionDataset(val)
        self.batch_size = int(cfg['batch_size'])
        self.accum = int(cfg['grad_accum'])
        if world_size * self.batch_size != len(TRAIN_TASKS):
            raise ValueError('4 GPUs × batch_size must equal 12 train tasks')
        if self.accum < 1:
            raise ValueError('grad_accum must be positive')
        self.max_frame_task = max(self.train_set.conteggi_task().values())
        self.steps_per_epoch = math.ceil(self.max_frame_task / self.accum)
        self.global_batch = len(TRAIN_TASKS) * self.accum

        self.wrapper = EmbodimentFlowMatchingLoss(
            policy, gradient_checkpointing=bool(cfg['qwen_gradient_checkpointing'])
        )
        head = policy.model.action_model
        head_params = [p for p in head.parameters() if p.requires_grad]
        embodiment_param = self.wrapper.embodied_embedding
        self.params = head_params + [embodiment_param]
        assert embodiment_param.dtype == torch.bfloat16
        self.optimizer = torch.optim.AdamW(
            [{'params': head_params, 'lr': float(cfg['learning_rate']), 'name': 'dit'},
             {'params': [embodiment_param], 'lr': float(cfg['embedding_learning_rate']),
              'name': 'embodiment'}],
            betas=(0.9, 0.95), eps=1e-8, weight_decay=float(cfg['weight_decay']),
        )
        total = self.steps_per_epoch * int(cfg['epochs'])
        warmup = int(cfg['warmup_steps'])

        def cosine_lambda(max_lr, min_lr):
            ratio = min_lr / max_lr
            def value(step):
                if step < warmup:
                    return (step + 1) / max(1, warmup)
                progress = min(1.0, (step - warmup) / max(1, total - warmup))
                return ratio + (1 - ratio) * (1 + math.cos(math.pi * progress)) / 2
            return value

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            [cosine_lambda(float(cfg['learning_rate']), float(cfg['min_learning_rate'])),
             cosine_lambda(float(cfg['embedding_learning_rate']),
                           float(cfg['embedding_min_learning_rate']))]
        )
        self.ddp = DDP(self.wrapper, device_ids=[local_rank], output_device=local_rank,
                       broadcast_buffers=False, find_unused_parameters=False)
        self.optimizer.zero_grad(set_to_none=True)
        if latest is not None:
            self.resume(Path(latest))
        if rank == 0:
            print(json.dumps({
                'stage': 'action_head_embedding', 'loaded_from': str(latest or cfg['pretrained_path']),
                'resume_epoch': self.epoch_start, 'step': self.step,
                'trainable_dit': sum(p.numel() for p in head_params),
                'trainable_embodiment': embodiment_param.numel(),
                'embodiment_dtype': str(embodiment_param.dtype),
                'steps_per_epoch': self.steps_per_epoch,
                'train_frames_original': len(self.train_set),
                'validation_frames': len(self.val_set),
            }, ensure_ascii=False), flush=True)

    def _batch(self, indices, dataset):
        return self.pre(collate([dataset[i] for i in indices]))

    def _optimizer_step(self, group):
        """No diagnostic checks in the production loop (just standard grad clipping)."""
        micro_global = len(TRAIN_TASKS)
        num_micro = len(group) // micro_global
        local_sum = 0.
        for micro in range(num_micro):
            begin = micro * micro_global + self.rank * self.batch_size
            indices = group[begin:begin + self.batch_size]
            context = nullcontext() if micro == num_micro - 1 else self.ddp.no_sync()
            with context:
                sample_losses = self.ddp(self._batch(indices, self.train_set))
                batch_sum = sample_losses.sum()
                (batch_sum * (self.world_size / len(group))).backward()
            local_sum += float(batch_sum.detach())

        # Smoke only: collect diagnostics without blocking the real training.
        if self.smoke_mode:
            emb = self.ddp.module.embodied_embedding
            grad = emb.grad
            self.smoke_grad_norm = (float(torch.linalg.vector_norm(grad.float()))
                                    if grad is not None else None)
            self.smoke_before = emb.detach().clone()
        torch.nn.utils.clip_grad_norm_(self.params, float(self.cfg['grad_clip_norm']),
                                       error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        if self.smoke_mode:
            delta = self.ddp.module.embodied_embedding.detach() - self.smoke_before
            self.smoke_update_norm = float(torch.linalg.vector_norm(delta.float()))
            self.smoke_changed = int(torch.count_nonzero(delta).item())
            self.smoke_total = delta.numel()
        return local_sum

    smoke_mode = False

    def epoch(self, epoch, *, one_step=False):
        self.ddp.train()
        order = self.train_set.epoch_indices(int(self.cfg['seed']), epoch)
        local_total = 0.
        for begin in range(0, len(order), self.global_batch):
            group = order[begin:begin + self.global_batch]
            local_total += self._optimizer_step(group)
            if self.rank == 0 and self.step % int(self.cfg['log_every']) == 0:
                print(f'epoch={epoch + 1} step={self.step} '
                      f'lr_DiT={self.optimizer.param_groups[0]["lr"]:.3g} '
                      f'lr_embedding={self.optimizer.param_groups[1]["lr"]:.3g}', flush=True)
            if one_step:
                break
        count = min(self.global_batch, len(order)) if one_step else len(order)
        total = torch.tensor([local_total], dtype=torch.float64, device=self.device)
        dist.all_reduce(total)
        return float(total.item() / count)

    @torch.no_grad()
    def validation(self, *, max_batches=None):
        self.ddp.eval()
        sums = torch.zeros(len(TRAIN_TASKS), dtype=torch.float64, device=self.device)
        counts = torch.zeros(len(TRAIN_TASKS), dtype=torch.float64, device=self.device)
        to_pos = {task: i for i, task in enumerate(TRAIN_TASKS)}
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.manual_seed(int(self.cfg['seed']))
            torch.cuda.manual_seed(int(self.cfg['seed']))
            for batch_num, begin in enumerate(range(self.rank * self.batch_size,
                                      len(self.val_set), self.world_size * self.batch_size)):
                if max_batches is not None and batch_num >= max_batches:
                    break
                indices = list(range(begin, min(begin + self.batch_size, len(self.val_set))))
                losses = self.ddp.module(self._batch(indices, self.val_set))
                for position, sample_index in enumerate(indices):
                    episode_id, _ = self.val_set.indici[sample_index]
                    task = self.val_set.episodes[episode_id].task_id
                    task_pos = to_pos[task]
                    sums[task_pos] += losses[position].double()
                    counts[task_pos] += 1
        dist.all_reduce(sums)
        dist.all_reduce(counts)
        means = sums / counts.clamp_min(1)
        valid_tasks = counts > 0
        macro = means[valid_tasks].mean() if valid_tasks.any() else torch.zeros((), device=self.device)
        return {'macro_task_loss': float(macro),
                'frame_weighted_loss': float(sums.sum() / counts.sum().clamp_min(1)),
                'by_task': {f'{task:02d}': float(means[i]) for i, task in enumerate(TRAIN_TASKS)
                            if counts[i] > 0},
                'sample_count': int(counts.sum().item())}

    def save(self, next_epoch):
        rng = [None] * self.world_size
        dist.all_gather_object(rng, _rng_state())
        dist.barrier()
        if self.rank == 0:
            sequence = self.sequence + 1
            target = _next_slot(self.root)
            temporary = Path(tempfile.mkdtemp(dir=self.root, prefix='.incomplete_'))
            try:
                # The only modification to the normal LeRobot checkpoint is
                # overwriting the one original BF16 Qwen embedding row.
                self.ddp.module.synchronize_export_embedding()
                esporta(self.ddp.module.policy, self.pre, self.post,
                        temporary / 'pretrained_model')
                torch.save({
                    'optimizer': self.optimizer.state_dict(),
                    'scheduler': self.scheduler.state_dict(), 'rng': rng,
                    'embodiment_bf16': self.ddp.module.embodied_embedding.detach().cpu().clone(),
                }, temporary / 'trainer_state.pt')
                metadata = {
                    'format_version': CHECKPOINT_FORMAT, 'stage': 'action_head_embedding',
                    'sequence': sequence, 'next_epoch': next_epoch, 'step': self.step,
                    'fingerprint': self.stats['fingerprint'], 'config': self.cfg,
                    'world_size': self.world_size, 'embodied_token_id': self.ddp.module.token_id,
                    'source_wm_checkpoint': self.cfg['pretrained_path'],
                }
                (temporary / 'metadata.json').write_text(json.dumps(metadata, indent=2))
                if target.exists():
                    shutil.rmtree(target)
                os.replace(temporary, target)
                self.sequence = sequence
                print(f'[EMB CHECKPOINT] step={self.step} sequence={sequence} path={target}', flush=True)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        dist.barrier()

    def resume(self, checkpoint):
        metadata = json.loads((checkpoint / 'metadata.json').read_text(encoding='utf-8'))
        if (metadata['fingerprint'] != self.stats['fingerprint'] or
            metadata['config'] != self.cfg or metadata['world_size'] != self.world_size or
            metadata['stage'] != 'action_head_embedding' or
            metadata['embodied_token_id'] != self.ddp.module.token_id):
            raise ValueError('Resume incompatible with dataset, config, GPU count, or token ID')
        weights = load_file(checkpoint / 'pretrained_model/model.safetensors', device='cpu')
        self.ddp.module.policy.load_state_dict(weights, strict=True)
        training = torch.load(checkpoint / 'trainer_state.pt', map_location='cpu', weights_only=True)
        self.ddp.module.restore_trainable_embedding(training['embodiment_bf16'])
        self.optimizer.load_state_dict(training['optimizer'])
        self.scheduler.load_state_dict(training['scheduler'])
        _restore_rng(training['rng'][self.rank])
        self.epoch_start = int(metadata['next_epoch'])
        self.step = int(metadata['step'])
        self.sequence = int(metadata['sequence'])
        if self.rank == 0:
            print(f'[EMB RESUME] epoch={self.epoch_start}, step={self.step}, '
                  f'from={checkpoint}', flush=True)
