"""Run stage-2 training with the WM-only backbone and one trainable BF16 token.

CPU: python -m action_head_embedding.train --config ... --stats-only
DDP: torchrun --standalone --nnodes=1 --nproc-per-node=4 -m action_head_embedding.train --config ...
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from vla_jepa_offline.train import init_distributed
from action_head.dataset import ActionDataset, collate, prepara_dati
from action_head.processors import crea_processors
from .policy import (load_frozen_wm_policy, replace_embodiment_during_forward,
                     resolve_pretrained_directory)
from .trainer import Trainer, ultimo_checkpoint


def validate_config(cfg):
    keys = ('dataset_root', 'split_manifest', 'pretrained_path', 'output_root', 'seed',
            'val_tfrecord', 'val_scripted', 'batch_size', 'grad_accum', 'epochs',
            'learning_rate', 'embedding_learning_rate', 'weight_decay', 'warmup_steps',
            'min_learning_rate', 'embedding_min_learning_rate', 'grad_clip_norm',
            'repeated_diffusion_steps', 'log_every', 'qwen_gradient_checkpointing')
    missing = sorted(set(keys) - set(cfg))
    if missing:
        raise ValueError(f'Missing YAML fields: {missing}')
    for name in ('learning_rate', 'embedding_learning_rate', 'min_learning_rate',
                 'embedding_min_learning_rate', 'grad_clip_norm'):
        if float(cfg[name]) <= 0:
            raise ValueError(f'{name} must be positive')
    for max_name, min_name in (('learning_rate', 'min_learning_rate'),
                               ('embedding_learning_rate', 'embedding_min_learning_rate')):
        if float(cfg[min_name]) > float(cfg[max_name]):
            raise ValueError(f'{min_name} cannot exceed {max_name}')
    for name in ('batch_size', 'grad_accum', 'epochs', 'repeated_diffusion_steps', 'log_every'):
        if int(cfg[name]) < 1:
            raise ValueError(f'{name} must be positive')
    if int(cfg['warmup_steps']) < 0 or float(cfg['weight_decay']) < 0:
        raise ValueError('Invalid warmup_steps or weight_decay')


def smoke_equivalence(trainer):
    """One-time smoke-only check that installing the hook preserves initial z."""
    wrapper = trainer.ddp.module
    wrapper.eval()
    with torch.no_grad():
        batch = trainer._batch([0], trainer.train_set)
        native = wrapper.policy._prepare_model_inputs(batch, training=True)
        with torch.random.fork_rng(devices=[trainer.device.index]):
            torch.manual_seed(1000)
            reference, _ = wrapper.policy.model._encode_qwen(
                native['images'], native['instructions'], need_action_tokens=False)
            diagnostics = {}
            with replace_embodiment_during_forward(wrapper._embedding_table(), wrapper.token_id,
                                                   wrapper.embodied_embedding, diagnostics):
                candidate, _ = wrapper.policy.model._encode_qwen(
                    native['images'], native['instructions'], need_action_tokens=False)
    largest_delta = float((reference.float() - candidate.float()).abs().max())
    if diagnostics.get('matches', 0) != int(wrapper.policy.config.num_embodied_action_tokens_per_instruction):
        raise AssertionError(f'Smoke: expected 32 embodiment appearances, got {diagnostics}')
    if not torch.equal(reference, candidate):
        raise AssertionError(f'Smoke: initial BF16 embedding substitution changed Qwen z, max_delta={largest_delta}')
    if trainer.rank == 0:
        print(f'[EMB SMOKE] initial_z_equal=True, max_delta={largest_delta}, '
              f'embodiment_occurrences={diagnostics["matches"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--stats-only', action='store_true')
    parser.add_argument('--preflight-checkpoint', action='store_true',
                        help='Check the WM-only slot structure without loading Qwen on GPU')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-verify', action='store_true')
    args = parser.parse_args()
    if args.smoke and args.smoke_verify:
        parser.error('Select only one of --smoke and --smoke-verify')
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    validate_config(cfg)

    if args.preflight_checkpoint:
        source = resolve_pretrained_directory(cfg['pretrained_path'])
        from safetensors import safe_open
        with safe_open(source / 'model.safetensors', framework='pt', device='cpu') as tensors:
            keys = tensors.keys()
            prefixes = ['model.qwen.', 'model.action_model.', 'model.video_predictor.']
            for prefix in prefixes:
                if not any(k.startswith(prefix) for k in keys):
                    raise RuntimeError(f'Missing {prefix} in {source}')
        print(f'[EMB PREFLIGHT] WM-only checkpoint OK: {source}')
        return

    if args.stats_only:
        train, val, stats = prepara_dati(cfg['dataset_root'], cfg['split_manifest'], cfg['seed'],
                                         cfg['val_tfrecord'], cfg['val_scripted'])
        counts = ActionDataset(train).conteggi_task()
        print(json.dumps({'train_episodes': len(train), 'val_episodes': len(val),
                          'frames_by_task': counts,
                          'balanced_frames_per_epoch': 12 * max(counts.values()),
                          'optimizer_steps_per_epoch':
                          (max(counts.values()) + cfg['grad_accum'] - 1) // cfg['grad_accum'],
                          'action_statistics': stats}, indent=2))
        return

    rank, local_rank, world_size = init_distributed()
    try:
        if world_size != 4:
            raise ValueError('The project sampler expects exactly four GPUs')
        # Same seeds on every rank; task ordering is partitioned by rank.
        random.seed(int(cfg['seed']))
        np.random.seed(int(cfg['seed']))
        torch.manual_seed(int(cfg['seed']))
        torch.cuda.manual_seed(int(cfg['seed']))

        payload = [prepara_dati(cfg['dataset_root'], cfg['split_manifest'], cfg['seed'],
                                cfg['val_tfrecord'], cfg['val_scripted']) if rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        train, val, stats = payload[0]

        root = Path(cfg['output_root']) / ('smoke' if (args.smoke or args.smoke_verify) else '')
        latest = ultimo_checkpoint(root)
        source = latest / 'pretrained_model' if latest else cfg['pretrained_path']
        policy = load_frozen_wm_policy(source, local_rank, from_stage2=(latest is not None))
        policy.config.repeated_diffusion_steps = int(cfg['repeated_diffusion_steps'])
        pre, post = crea_processors(policy.config, stats)

        # Preserve the existing E1-E4 MIN_MAX preprocessing contract.
        raw = collate([ActionDataset(train)[0]])
        restored = post(pre(raw)['action'][:, 0, :]).cpu()
        if not torch.allclose(restored, raw['action'][:, 0, :], atol=2e-4, rtol=2e-4):
            raise ValueError('MIN_MAX processor round-trip failed')

        trainer = Trainer(cfg, policy, pre, post, train, val, stats, rank, local_rank,
                          world_size, smoke=(args.smoke or args.smoke_verify), latest=latest)
        if args.smoke_verify:
            if trainer.step != 1:
                raise ValueError(f'Smoke verify expected step=1, got {trainer.step}')
            table = trainer.ddp.module._embedding_table().weight
            emb = trainer.ddp.module.embodied_embedding
            if not torch.equal(table[trainer.ddp.module.token_id], emb):
                raise AssertionError('Exported Qwen token and resumed BF16 Parameter do not match')
            if rank == 0:
                print('[EMB SMOKE VERIFY] LeRobot weights, BF16 embedding, optimizer, '
                      'scheduler and RNG restored; original Qwen row == BF16 Parameter', flush=True)
            return
        if args.smoke:
            if latest:
                raise ValueError('Smoke directory already contains a checkpoint: use --smoke-verify')
            smoke_equivalence(trainer)
            table = trainer.ddp.module._embedding_table().weight
            original_row = table[trainer.ddp.module.token_id].detach().clone()
            if any(p.requires_grad for p in trainer.ddp.module.policy.model.qwen.parameters()):
                raise AssertionError('Smoke: a Qwen weight was erroneously unfrozen')
            trainer.smoke_mode = True
            trainer.ddp.module.smoke_diagnostics = {}
            train_loss = trainer.epoch(0, one_step=True)
            diag = trainer.ddp.module.smoke_diagnostics
            trainer.ddp.module.smoke_diagnostics = None
            if not torch.equal(table[trainer.ddp.module.token_id], original_row):
                raise AssertionError('Smoke: Qwen original embedding changed during optimizer step')
            val_metrics = trainer.validation(max_batches=2)
            trainer.save(next_epoch=0)
            if rank == 0:
                print(json.dumps({'smoke': 'PASS', 'train_loss': train_loss,
                                  'val_sample': val_metrics,
                                  'embedding_gradient_norm': trainer.smoke_grad_norm,
                                  'embedding_update_norm': trainer.smoke_update_norm,
                                  'embedding_changed_components': trainer.smoke_changed,
                                  'embedding_total_components': trainer.smoke_total,
                                  'hook_counts': diag,
                                  'note': 'Zero/small BF16 updates are reported, not treated as a failure.'},
                                 ensure_ascii=False), flush=True)
            return

        for epoch in range(trainer.epoch_start, int(cfg['epochs'])):
            train_loss = trainer.epoch(epoch)
            val_metrics = trainer.validation()
            trainer.save(next_epoch=epoch + 1)
            if rank == 0:
                report = {'stage': 'action_head_embedding', 'epoch': epoch + 1,
                          'step': trainer.step, 'train_loss': train_loss,
                          'val_macro_task_loss': val_metrics['macro_task_loss'],
                          'val_frame_weighted_loss': val_metrics['frame_weighted_loss'],
                          'val_by_task': val_metrics['by_task']}
                with (trainer.root / 'metrics.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(report) + '\n')
                print(report, flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
