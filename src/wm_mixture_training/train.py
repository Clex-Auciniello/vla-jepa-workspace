"""Entrypoint Esperimento 2: Qwen+World Model, TUTTA Mixture.

CPU: python -m wm_mixture_training.train --config ... --preflight-only
DDP: torchrun --standalone --nproc_per_node=4 -m wm_mixture_training.train --config ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from vla_jepa_offline.train import init_distributed
from joint_training.dataset import load_splits
from .dataset import WMVideoDataset
from .trainer import WMTrainer


def validate_config(cfg: dict) -> None:
    required = ("dataset_root", "pretrained_path", "output_root", "seed", "window_size",
                "stride", "action_horizon", "batch_size_per_gpu",
                "gradient_accumulation_steps", "max_runtime_minutes",
                "checkpoint_every_steps", "validate_every_epochs", "qwen_learning_rate",
                "predictor_learning_rate", "weight_decay", "lr_schedule",
                "warmup_steps", "lr_decay_steps", "min_lr_factor", "grad_clip_norm",
                "log_every_steps")
    missing = sorted(set(required) - set(cfg))
    if missing:
        raise ValueError(f"Campi YAML mancanti: {missing}")
    if "epochs" in cfg or "steps_per_epoch" in cfg or "source_sampling" in cfg:
        raise ValueError("Epoche reali, non usare epochs/steps_per_epoch/source_sampling")
    if int(cfg["seed"]) != 1000:
        raise ValueError("Seed fissato a 1000 su ogni GPU")
    if (int(cfg["window_size"]), int(cfg["stride"]), int(cfg["action_horizon"])) != (8, 5, 7):
        raise ValueError("Window/stride/horizon devono essere (8,5,7)")
    if int(cfg["batch_size_per_gpu"]) < 1 or int(cfg["gradient_accumulation_steps"]) < 1:
        raise ValueError("Batch e gradient accumulation devono essere positivi")
    if not 0 < float(cfg["max_runtime_minutes"]) < 420:
        raise ValueError("max_runtime_minutes deve essere in (0, 420)")
    for name in ("checkpoint_every_steps", "validate_every_epochs", "log_every_steps"):
        if int(cfg[name]) < 1:
            raise ValueError(f"{name} deve essere positivo")
    for name in ("qwen_learning_rate", "predictor_learning_rate", "grad_clip_norm"):
        if float(cfg[name]) <= 0:
            raise ValueError(f"{name} deve essere positivo")
    if float(cfg["weight_decay"]) < 0:
        raise ValueError("weight_decay deve essere non negativo")
    if str(cfg["lr_schedule"]) not in ("warmup_cosine", "warmup_constant"):
        raise ValueError("lr_schedule non supportato")
    if int(cfg["warmup_steps"]) < 0 or int(cfg["lr_decay_steps"]) <= int(cfg["warmup_steps"]):
        raise ValueError("warmup_steps/lr_decay_steps invalidi")
    if not 0 <= float(cfg["min_lr_factor"]) <= 1:
        raise ValueError("min_lr_factor fuori [0,1]")


def dataset_summary(train, validation, fingerprint: str, origins: dict):
    return {"training": {"episodes": train.num_episodes, "windows": len(train),
                          "windows_by_source": train.source_counts(),
                          "episodes_by_source": dict(train.source_episodes)},
            "validation": {"episodes": validation.num_episodes,
                           "windows": len(validation),
                           "windows_by_source": validation.source_counts()},
            "origins": origins, "dataset_fingerprint": fingerprint}


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-verify", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.smoke_verify:
        parser.error("Smoke e smoke-verify mutuamente esclusivi")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    validate_config(cfg)

    # Python, NumPy, Torch e CUDA partono dallo STESSO seed per ciascun rank.
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rank, local_rank, world_size = (0, 0, 1) if args.preflight_only else init_distributed()
    try:
        if not args.preflight_only and world_size != 4:
            raise RuntimeError(f"Attese 4 GPU DDP: world_size={world_size}")
        all_splits = (load_splits(cfg["dataset_root"],
                                  window_size=int(cfg["window_size"]),
                                  stride=int(cfg["stride"]),
                                  action_horizon=int(cfg["action_horizon"]))
                      if rank == 0 else None)
        if world_size > 1:
            shared = [all_splits]
            dist.broadcast_object_list(shared, src=0)
            all_splits = shared[0]
        joint, wm, val, action_stats, fingerprint = all_splits
        train = WMVideoDataset(joint, wm)
        validation = WMVideoDataset(val)
        if train.episode_paths & validation.episode_paths:
            raise RuntimeError("Data leakage: train e validation condividono PKL")
        origins = {"joint_sources": joint.source_counts(), "wm_only_sources": wm.source_counts()}
        if rank == 0:
            print(json.dumps(dataset_summary(train, validation, fingerprint, origins),
                             ensure_ascii=False, indent=2), flush=True)
        if args.preflight_only:
            return
        if not Path(cfg["pretrained_path"]).expanduser().is_dir():
            raise FileNotFoundError(f"Checkpoint DROID assente: {cfg['pretrained_path']}")
        trainer = WMTrainer(cfg, rank=rank, local_rank=local_rank, world_size=world_size,
                            train_set=train, validation_set=validation,
                            action_stats=action_stats, dataset_fingerprint=fingerprint,
                            smoke=bool(args.smoke or args.smoke_verify))
        if args.smoke_verify:
            if trainer.global_step != 1:
                raise RuntimeError(f"Smoke verify attende global_step=1; trovato {trainer.global_step}")
            if rank == 0:
                print("[WM SMOKE VERIFY] weights + optimizer + scheduler + RNG: OK", flush=True)
            dist.barrier()
            return
        if args.smoke:
            if trainer.global_step != 0:
                raise ValueError("Output smoke già usato: pulirlo o usare un output_root nuovo")
            metrics, offset, _ = trainer.train_epoch(0, smoke=True)
            val_result = trainer.validate(limit=4)
            ckpt = trainer.save(next_epoch=0, step_in_epoch=offset)
            if rank == 0:
                print(f"[WM SMOKE] step=1 metrics={metrics} val={val_result} ckpt={ckpt}",
                      flush=True)
            return

        deadline = started + float(cfg["max_runtime_minutes"]) * 60.
        epoch = trainer.next_epoch
        start_step = trainer.next_step_in_epoch
        while True:
            def after_step(step_in_epoch: int, total_steps: int) -> bool:
                if rank == 0:
                    stop = time.monotonic() >= deadline
                    periodic = (trainer.global_step % int(cfg["checkpoint_every_steps"]) == 0)
                    # Save fuori da questo callback se epoca conclusa, tranne stop.
                    save_now = stop or (periodic and step_in_epoch < total_steps)
                    flags = [int(stop), int(save_now)]
                else:
                    flags = [0, 0]
                control = torch.tensor(flags, device=f"cuda:{local_rank}", dtype=torch.int32)
                dist.broadcast(control, src=0)
                stop, save_now = map(bool, control.tolist())
                if save_now:
                    ended = (step_in_epoch == total_steps)
                    checkpoint = trainer.save(next_epoch=epoch + int(ended),
                                              step_in_epoch=0 if ended else step_in_epoch)
                    if rank == 0:
                        print(f"[WM CHECKPOINT] global_step={trainer.global_step} "
                              f"epoch={epoch + 1} offset={step_in_epoch} "
                              f"time_limit={stop} path={checkpoint}", flush=True)
                return stop

            expired = int(time.monotonic() >= deadline) if rank == 0 else 0
            control = torch.tensor([expired], device=f"cuda:{local_rank}", dtype=torch.int32)
            dist.broadcast(control, src=0)
            if bool(control.item()):
                if rank == 0:
                    print("[WM TIME LIMIT] budget esaurito prima di nuovo step", flush=True)
                break
            metrics, offset, stopped = trainer.train_epoch(
                epoch, start_step=start_step, on_step_end=after_step)
            if stopped:
                if rank == 0:
                    print(f"[WM TIME LIMIT] stop dopo step {trainer.global_step}; "
                          "rilanciare lo stesso job per riprendere", flush=True)
                break
            checkpoint = trainer.save(next_epoch=epoch + 1, step_in_epoch=0)
            if rank == 0:
                print(f"[WM EPOCH COMPLETE] epoch={epoch + 1} step={trainer.global_step} "
                      f"checkpoint={checkpoint}", flush=True)
            due_val = (epoch + 1) % int(cfg["validate_every_epochs"]) == 0
            run_val = (int(due_val and time.monotonic() < deadline - 600.) if rank == 0 else 0)
            flag = torch.tensor([run_val], dtype=torch.int32, device=f"cuda:{local_rank}")
            dist.broadcast(flag, src=0)
            validation_result = trainer.validate() if flag.item() else None
            trainer.write_metrics({"epoch": epoch + 1, "global_step": trainer.global_step,
                                   "train": metrics, "validation": validation_result,
                                   "full_coverage": True, "checkpoint": str(checkpoint) if rank == 0 else None,
                                   "partial_epoch_resume": bool(start_step)})
            epoch += 1
            start_step = 0
        if rank == 0:
            print("WM MIXTURE TRAINING: job concluso, resume disponibile", flush=True)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
