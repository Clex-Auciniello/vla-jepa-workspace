"""Entrypoint DDP Esperimento 1: joint VLA-JEPA su mixture_training.

Preflight solo CPU:
 python -m joint_training.train --config src/joint_training/configs/joint_training.yaml --preflight-only

4 GPU:
 torchrun --standalone --nproc_per_node=4 -m joint_training.train --config ...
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
from .dataset import load_splits
from .trainer import JointTrainer


def validate_config(cfg: dict) -> None:
    required = ("dataset_root", "output_root", "pretrained_path", "seed", "max_runtime_minutes",
                "batch_size_per_gpu", "joint_microbatches_per_step", "wm_microbatches_per_step",
                "checkpoint_every_steps", "validate_every_epochs", "lr_schedule",
                "joint_stream_weight", "wm_only_stream_weight",
                "qwen_learning_rate", "predictor_learning_rate", "action_head_learning_rate",
                "weight_decay", "warmup_steps", "min_lr_factor", "lr_decay_steps", "grad_clip_norm",
                "repeated_diffusion_steps", "log_every_steps", "window_size", "stride",
                "action_horizon")
    missing = [x for x in required if x not in cfg]
    if missing:
        raise ValueError(f"Campi YAML mancanti: {missing}")
    deprecated = {"steps_per_epoch", "checkpoint_every_minutes", "source_sampling",
                  "joint_source_weights", "wm_source_weights", "epochs"} & set(cfg)
    if deprecated:
        raise ValueError(f"Chiavi della vecchia versione incompatibili con epoche reali: {sorted(deprecated)}")
    if int(cfg["seed"]) != 1000:
        raise ValueError("Questo esperimento fissa seed=1000 per tutti i rank")
    if (int(cfg["window_size"]), int(cfg["stride"]), int(cfg["action_horizon"])) != (8, 5, 7):
        raise ValueError("Finestra, stride e horizon devono essere (8,5,7)")
    if not 0 < float(cfg["max_runtime_minutes"]) < 420:
        raise ValueError("max_runtime_minutes deve essere >0 e <420 (limite Slurm 7h)")
    if int(cfg["checkpoint_every_steps"]) < 1:
        raise ValueError("checkpoint_every_steps deve essere >=1")
    if int(cfg["validate_every_epochs"]) < 1:
        raise ValueError("validate_every_epochs deve essere >=1")
    if cfg["lr_schedule"] not in ("warmup_constant", "warmup_cosine"):
        raise ValueError("lr_schedule deve essere warmup_constant oppure warmup_cosine")
    if int(cfg["lr_decay_steps"]) <= int(cfg["warmup_steps"]):
        raise ValueError("lr_decay_steps deve superare warmup_steps")
    if float(cfg["joint_stream_weight"]) <= 0 or float(cfg["wm_only_stream_weight"]) <= 0:
        raise ValueError("I pesi dei due stream devono essere positivi")
    if int(cfg["log_every_steps"]) < 1 or int(cfg["repeated_diffusion_steps"]) < 1:
        raise ValueError("log_every_steps e repeated_diffusion_steps devono essere >=1")
    if any(float(cfg[k]) <= 0 for k in ("qwen_learning_rate", "predictor_learning_rate",
                                        "action_head_learning_rate", "grad_clip_norm")):
        raise ValueError("Learning rate e grad_clip_norm devono essere positivi")
    if not (0 <= float(cfg["min_lr_factor"]) <= 1):
        raise ValueError("min_lr_factor fuori da [0,1]")
    if int(cfg["warmup_steps"]) < 0:
        raise ValueError("warmup_steps negativo")


def summary(datasets):
    joint, wm, val, stats, fingerprint = datasets
    return {"robot_joint": {"episodes": len(joint.episodes), "windows": len(joint),
                             "source_windows": joint.source_counts()},
            "wm_only": {"episodes": len(wm.episodes), "windows": len(wm),
                        "source_windows": wm.source_counts()},
            "validation": {"episodes": len(val.episodes), "windows": len(val)},
            "action_min": stats["min"], "action_max": stats["max"],
            "dataset_fingerprint": fingerprint}


def main():
    job_start = time.monotonic()  # includes model initialization and dataset indexing
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Un optimizer step + validation breve + checkpoint smoke")
    parser.add_argument("--smoke-verify", action="store_true", help="Ricarica e verifica checkpoint smoke")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    validate_config(cfg)
    if args.smoke and args.smoke_verify:
        parser.error("--smoke e --smoke-verify sono mutuamente esclusivi")
    # The same initial seed on every GPU, intentionally NOT seed + rank.
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if args.preflight_only:
        data = load_splits(cfg["dataset_root"], window_size=int(cfg["window_size"]),
                           stride=int(cfg["stride"]), action_horizon=int(cfg["action_horizon"]))
        print(json.dumps(summary(data), ensure_ascii=False, indent=2), flush=True)
        return
    rank, local_rank, world_size = init_distributed()
    try:
        if world_size != 4:
            raise RuntimeError(f"Training previsto su 4 GPU, attuali world_size={world_size}")
        # Build index ONCE to reduce filesystem load: catalog/index are serializable.
        # All 4 ranks will share the exact same window ids.
        datasets = (load_splits(cfg["dataset_root"], window_size=int(cfg["window_size"]),
                                stride=int(cfg["stride"]), action_horizon=int(cfg["action_horizon"]))
                    if rank == 0 else None)
        shared = [datasets]
        dist.broadcast_object_list(shared, src=0)
        joint, wm, val, stats, fingerprint = shared[0]
        if rank == 0:
            print(json.dumps(summary((joint, wm, val, stats, fingerprint)),
                             ensure_ascii=False, indent=2), flush=True)
        # A missing DROID checkpoint path is an explicit stop; never silently
        # use E1/E2/E3/E4 weights or construct a random model.
        if not Path(cfg["pretrained_path"]).expanduser().is_dir():
            raise FileNotFoundError(f"Impostare pretrained_path al checkpoint DROID: {cfg['pretrained_path']}")
        trainer = JointTrainer(cfg, rank=rank, local_rank=local_rank, world_size=world_size,
                               joint_set=joint, wm_set=wm, validation_set=val,
                               stats=stats, dataset_fingerprint=fingerprint,
                               smoke=bool(args.smoke or args.smoke_verify))
        if args.smoke_verify:
            if trainer.global_step != 1:
                raise RuntimeError(f"Smoke resume atteso step=1, trovato {trainer.global_step}")
            if rank == 0:
                print("[SMOKE VERIFY] checkpoint, optimizer, scheduler, RNG recuperati: OK", flush=True)
            dist.barrier()
            return
        if args.smoke:
            if trainer.global_step != 0:
                raise RuntimeError("Cartella smoke già usata: scegliere un output_root nuovo")
            metrics, step_in_epoch, _ = trainer.train_epoch(0, smoke=True)
            val_metrics = trainer.validate(limit=4)
            checkpoint = trainer.save(next_epoch=0, step_in_epoch=step_in_epoch)
            if rank == 0:
                print(f"[SMOKE] step=1, train={metrics}, validation={val_metrics}, checkpoint={checkpoint}", flush=True)
            return
        # Epoche REALI, senza limite massimo. Gli N optimizer step di ogni epoca
        # sono determinati dalla copertura completa di ENTRAMBI gli stream.
        # Il job termina esclusivamente al limite temporale, dopo un optimizer
        # step completo e con checkpoint (anche prima dei 500 step).
        deadline = job_start + float(cfg["max_runtime_minutes"]) * 60.0
        epoch = trainer.next_epoch
        start_step = trainer.next_step_in_epoch

        while True:
            def after_step(step_in_epoch: int, steps_this_epoch: int) -> bool:
                if rank == 0:
                    stop = time.monotonic() >= deadline
                    due_steps = trainer.global_step % int(cfg["checkpoint_every_steps"]) == 0
                    # Fine epoca: salvataggio esterno (o qui se stop e' attivo).
                    checkpoint_now = stop or (due_steps and step_in_epoch < steps_this_epoch)
                    flags = [int(stop), int(checkpoint_now)]
                else:
                    flags = [0, 0]
                control = torch.tensor(flags, dtype=torch.int32,
                                       device=f"cuda:{local_rank}")
                dist.broadcast(control, src=0)
                stop, checkpoint_now = map(bool, control.tolist())
                if checkpoint_now:
                    at_boundary = (step_in_epoch == steps_this_epoch)
                    path = trainer.save(next_epoch=epoch + int(at_boundary),
                                        step_in_epoch=0 if at_boundary else step_in_epoch)
                    if rank == 0:
                        print(f"[CHECKPOINT] step={trainer.global_step}, "
                              f"epoch={epoch+1}, offset={step_in_epoch}, "
                              f"timeout={stop}, slot={path}", flush=True)
                return stop

            # Controllo del budget anche PRIMA di iniziare/riprendere l'epoca.
            expired = int(time.monotonic() >= deadline) if rank == 0 else 0
            control = torch.tensor([expired], dtype=torch.int32,
                                   device=f"cuda:{local_rank}")
            dist.broadcast(control, src=0)
            if control.item():
                if rank == 0:
                    print("[TIME LIMIT] Budget esaurito prima di un nuovo step", flush=True)
                break

            metrics, step_offset, halted = trainer.train_epoch(
                epoch, start_step=start_step, on_step_end=after_step)
            if halted:
                if rank == 0:
                    print(f"[TIME LIMIT] Stop pulito dopo optimizer step {trainer.global_step}; "
                          "rilanciare lo stesso job per riprendere", flush=True)
                break

            # Epoca reale completata: salva SEMPRE, prima della validation.
            # Non aggiungiamo checkpoint duplicati quando il 500-esimo step
            # coincide con l'ultimo step dell'epoca.
            checkpoint = trainer.save(next_epoch=epoch + 1, step_in_epoch=0)
            if rank == 0:
                print(f"[EPOCH COMPLETE] epoch={epoch+1}, "
                      f"step={trainer.global_step}, checkpoint={checkpoint}", flush=True)

            # Validation sugli episodi merged separati. Evitiamo di lanciarla
            # negli ultimi minuti prima del limite, per non perdere il tempo
            # necessario al termine pulito del job (checkpoint gia' salvato).
            do_validate = ((epoch + 1) % int(cfg["validate_every_epochs"]) == 0)
            if rank == 0:
                run_val = int(do_validate and time.monotonic() < deadline - 600)
            else:
                run_val = 0
            val_control = torch.tensor([run_val], dtype=torch.int32,
                                       device=f"cuda:{local_rank}")
            dist.broadcast(val_control, src=0)
            val_metrics = trainer.validate() if val_control.item() else None
            trainer.write_metrics({"epoch": epoch + 1, "global_step": trainer.global_step,
                                   "train": metrics, "validation": val_metrics,
                                   "checkpoint": str(checkpoint) if rank == 0 else None,
                                   "partial_epoch_resume": bool(start_step),
                                   "full_coverage": True})
            epoch += 1
            start_step = 0
        if rank == 0:
            print("JOINT TRAINING: fine del job Slurm, resume disponibile", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
