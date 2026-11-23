"""Stage 2: WM-mixture checkpoint -> frozen WM-predictive conditioning -> robot actions.

CPU: python -m action_head_wm_conditioned.train --config ... --stats-only
DDP: torchrun --standalone --nnodes=1 --nproc-per-node=4 -m action_head_wm_conditioned.train --config ...
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from vla_jepa_offline.train import init_distributed
from action_head.dataset import ActionDataset, collate as old_collate, prepara_dati
from action_head.processors import crea_processors
from action_head_embedding.policy import resolve_pretrained_directory
from .dataset import ObservedPairActionDataset, VIDEO_BATCH_KEY
from .policy import load_policy_with_frozen_wm
from .trainer import STAGE, Trainer, ultimo_checkpoint


def validate_config(cfg):
    required = (
        "pretrained_path", "output_root", "dataset_root", "split_manifest", "seed",
        "val_tfrecord", "val_scripted", "batch_size", "grad_accum", "epochs",
        "repeated_diffusion_steps", "learning_rate", "min_learning_rate",
        "embedding_learning_rate", "embedding_min_learning_rate", "weight_decay",
        "warmup_steps", "grad_clip_norm", "log_every", "qwen_gradient_checkpointing",
        "checkpoint_every_steps", "max_runtime_minutes",
    )
    missing = sorted(set(required) - set(cfg))
    if missing:
        raise ValueError(f"Missing YAML fields: {missing}")
    for name in ("learning_rate", "min_learning_rate", "embedding_learning_rate",
                 "embedding_min_learning_rate", "grad_clip_norm"):
        if float(cfg[name]) <= 0:
            raise ValueError(f"{name} must be > 0")
    for top, floor in (("learning_rate", "min_learning_rate"),
                       ("embedding_learning_rate", "embedding_min_learning_rate")):
        if float(cfg[floor]) > float(cfg[top]):
            raise ValueError(f"{floor} cannot exceed {top}")
    for name in ("batch_size", "grad_accum", "epochs", "repeated_diffusion_steps",
                 "log_every", "checkpoint_every_steps"):
        if int(cfg[name]) < 1:
            raise ValueError(f"{name} must be positive")
    if int(cfg["warmup_steps"]) < 0 or float(cfg["weight_decay"]) < 0:
        raise ValueError("Invalid warmup or weight_decay")
    if not (0 < float(cfg["max_runtime_minutes"]) < 420):
        raise ValueError("Application time budget must be between 0 and 420 minutes")
    if int(cfg["batch_size"]) != 3 or int(cfg["seed"]) != 1000:
        raise ValueError("Use the original 4-GPU, 12-task sampler (batch_size=3, seed=1000)")


def check_checkpoint(path):
    from safetensors import safe_open
    source = resolve_pretrained_directory(path)
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as tensors:
        keys = tensors.keys()
        for prefix in ("model.qwen.", "model.action_model.", "model.video_predictor."):
            if not any(key.startswith(prefix) for key in keys):
                raise RuntimeError(f"WM-only source missing {prefix}: {source}")
    return str(source)


def smoke_checks(trainer):
    """Run only in --smoke, never in the real optimizer loop."""
    wrapper = trainer.ddp.module
    wrapper.eval()
    sample = trainer._batch([0], trainer.train_set)
    video = sample[VIDEO_BATCH_KEY]
    # The batch contains CURRENT RGB (Qwen) and exactly two observed frames
    # (WM). The smoke verifies the forward output and gradient flow once.
    with torch.no_grad():
        native = wrapper.policy._prepare_model_inputs(sample, training=False)
        diag = {}
        wrapper.smoke_diagnostics = diag
        conditioning = wrapper.build_conditioning(native, video)
        wrapper.smoke_diagnostics = None
        if tuple(video.shape[1:]) != (2, 2, 3, 224, 224):
            raise AssertionError(f"Unexpected observed video: {tuple(video.shape)}")
        if conditioning.shape[1] != 288 or conditioning.shape[2] != 2048:
            raise AssertionError(f"Unexpected [B,288,2048] conditioning: {conditioning.shape}")
        if diag.get("matches") != 32:
            raise AssertionError(f"Expected 32 BF16 substituted tokens, got {diag}")
        if any(p.requires_grad for p in wrapper.policy.model.qwen.parameters()):
            raise AssertionError("Smoke: Qwen mistakenly trainable")
        if any(p.requires_grad for p in wrapper.policy.model.video_predictor.parameters()):
            raise AssertionError("Smoke: World Predictor mistakenly trainable")
        if any(p.requires_grad for p in wrapper.policy.model.video_encoder.parameters()):
            raise AssertionError("Smoke: V-JEPA2 mistakenly trainable")
    if trainer.rank == 0:
        print(json.dumps({"smoke_prediction": "PASS", "video_shape": list(video.shape),
                          "conditioning_shape": list(conditioning.shape),
                          "hook_matches": diag.get("matches")}), flush=True)


def main():
    start_time = time.monotonic()  # include checkpoint loading in the 410-minute budget
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stats-only", action="store_true")
    parser.add_argument("--preflight-checkpoint", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-verify", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.smoke_verify:
        parser.error("--smoke and --smoke-verify are mutually exclusive")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    validate_config(cfg)

    if args.preflight_checkpoint:
        print(f"[WM-AH PREFLIGHT] Source checkpoint: {check_checkpoint(cfg['pretrained_path'])}")
        return

    if args.stats_only:
        train, val, stats = prepara_dati(cfg["dataset_root"], cfg["split_manifest"],
                                         cfg["seed"], cfg["val_tfrecord"], cfg["val_scripted"])
        counts = ActionDataset(train).conteggi_task()
        print(json.dumps({
            "source": "robot merged ONLY", "train_episodes": len(train),
            "validation_episodes": len(val), "original_train_frames": sum(counts.values()),
            "frames_per_task": counts, "balanced_frames_per_real_epoch": 12 * max(counts.values()),
            "steps_per_real_epoch": (max(counts.values()) + cfg["grad_accum"] - 1) // cfg["grad_accum"],
            "action_stats": stats,
        }, indent=2))
        return

    rank, local_rank, world_size = init_distributed()
    try:
        if world_size != 4:
            raise ValueError("This project sampler expects 4 GPU ranks")
        random.seed(int(cfg["seed"]))
        np.random.seed(int(cfg["seed"]))
        torch.manual_seed(int(cfg["seed"]))
        torch.cuda.manual_seed(int(cfg["seed"]))

        source_data = (prepara_dati(cfg["dataset_root"], cfg["split_manifest"],
                                    cfg["seed"], cfg["val_tfrecord"], cfg["val_scripted"])
                       if rank == 0 else None)
        shared = [source_data]
        dist.broadcast_object_list(shared, src=0)
        train, val, stats = shared[0]

        smoke = bool(args.smoke or args.smoke_verify)
        root = Path(cfg["output_root"]) / ("smoke" if smoke else "")
        latest = ultimo_checkpoint(root)
        source = latest / "pretrained_model" if latest else cfg["pretrained_path"]
        policy = load_policy_with_frozen_wm(source, local_rank)
        policy.config.repeated_diffusion_steps = int(cfg["repeated_diffusion_steps"])
        pre, post = crea_processors(policy.config, stats)

        raw = old_collate([ActionDataset(train)[0]])
        restored = post(pre(raw)["action"][:, 0, :]).cpu()
        if not torch.allclose(restored, raw["action"][:, 0, :], atol=2e-4, rtol=2e-4):
            raise ValueError("MIN_MAX pre/postprocessor round-trip changed")

        trainer = Trainer(cfg, policy, pre, post, train, val, stats, rank, local_rank,
                          world_size, smoke=smoke, latest=latest)
        trainer.started = start_time
        if args.smoke_verify:
            if trainer.step != 1 or trainer.step_in_epoch != 1 or trainer.epoch_start != 0:
                raise ValueError("Smoke-verify expects the saved one-step partial epoch")
            wrapper = trainer.ddp.module
            if not torch.equal(wrapper._embedding_table().weight[wrapper.token_id],
                               wrapper.embodied_embedding):
                raise AssertionError("Exported BF16 token differs from restored Parameter")
            smoke_checks(trainer)
            if rank == 0:
                print("[WM-AH SMOKE VERIFY] Resume of weights, optimizer, scheduler, RNG, "
                      "progress and BF16 token: PASS", flush=True)
            return
        if args.smoke:
            if latest is not None:
                raise ValueError("Smoke checkpoint already exists; use --smoke-verify")
            smoke_checks(trainer)
            trainer.smoke_mode = True
            original_row = trainer.ddp.module._embedding_table().weight[
                trainer.ddp.module.token_id].detach().clone()
            train_loss, _ = trainer.real_epoch(0, one_step=True)
            wrapper = trainer.ddp.module
            if not torch.equal(wrapper._embedding_table().weight[wrapper.token_id], original_row):
                raise AssertionError("Smoke: original frozen Qwen embedding changed before export")
            trainer.smoke_mode = False
            valid = trainer.validation(max_batches=2)
            trainer.save(next_epoch=0, step_in_epoch=trainer.step_in_epoch)
            if rank == 0:
                print(json.dumps({
                    "smoke": "PASS", "train_loss": train_loss, "validation_sample": valid,
                    "embedding_grad_norm": trainer.smoke_grad_norm,
                    "embedding_update_norm": trainer.smoke_update_norm,
                    "embedding_changed_components": trainer.smoke_changed,
                    "embedding_total_components": trainer.smoke_total,
                    "note": "Small/zero BF16 updates are reported only; not grounds to stop training",
                }), flush=True)
            return

        # If previous job saved a FULL real epoch just before timeout, run its
        # deferred validation now, rather than silently skipping that epoch.
        if trainer.pending_validation is not None:
            if rank == 0:
                print(f"[WM-AH DEFERRED VALIDATION] "
                      f"epoch={trainer.pending_validation['epoch']}", flush=True)
            trainer.record_validation(trainer.validation())

        for epoch in range(trainer.epoch_start, int(cfg["epochs"])):
            if trainer._time_limit_reached():
                if rank == 0:
                    print("[WM-AH TIME STOP] Job budget reached before next real epoch", flush=True)
                return
            train_loss, timed_out = trainer.real_epoch(epoch)
            if timed_out:
                return
            # No artificially short epochs; validation is full and un-oversampled.
            # If nearing the 7h job limit, the checkpoint has already been saved.
            if trainer._time_limit_reached():
                if rank == 0:
                    print(f"[WM-AH VALIDATION DEFERRED] epoch={epoch+1}; "
                          "will execute at the START of the resumed job", flush=True)
                return
            trainer.record_validation(trainer.validation())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
