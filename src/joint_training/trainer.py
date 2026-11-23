"""Trainer DDP VLA-JEPA su joint + WM-only, checkpoint e validation.

Nessun batch AH-only. Ogni optimizer step usa (almeno) un microbatch joint
ed uno WM-only. Solo joint attraversa la normalizzazione MIN_MAX delle action.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from action_head.processors import esporta
from vla_jepa_offline.trainer import _rng_state, _restore_rng

from .batch_builder import make_batch, normalize_joint_batch
from .policy import build_processors, load_joint_policy
from .sampler import JointEpochSampler

CHECKPOINT_FORMAT = 1


def _valid_slots(root: Path) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for name in ("checkpoint_A", "checkpoint_B"):
        p = root / name
        if not ((p / "metadata.json").is_file()
                and (p / "trainer_state.pt").is_file()
                and (p / "pretrained_model/config.json").is_file()
                and (p / "pretrained_model/model.safetensors").is_file()):
            continue
        try:
            meta = json.loads((p / "metadata.json").read_text())
            if meta.get("format_version") == CHECKPOINT_FORMAT:
                found.append((int(meta["sequence"]), p))
        except (ValueError, KeyError, TypeError):
            continue
    return found


def latest_checkpoint(root: Path) -> Path | None:
    # Si riprende dal piu' recente dei DUE slot completi.
    return max(_valid_slots(root), default=(0, None))[1]


def oldest_slot(root: Path) -> Path:
    # Uno slot vuoto/non valido si utilizza per primo; altrimenti il piu' vecchio.
    slots = _valid_slots(root)
    valid_paths = {p for _, p in slots}
    for name in ("checkpoint_A", "checkpoint_B"):
        candidate = root / name
        if candidate not in valid_paths:
            return candidate
    return min(slots)[1]


def _hash_config(cfg: dict, dataset_fingerprint: str, world_size: int) -> str:
    fingerprint = hashlib.sha256()
    fingerprint.update(json.dumps(cfg, sort_keys=True).encode())
    fingerprint.update(dataset_fingerprint.encode())
    fingerprint.update(f"world_size={world_size}".encode())
    return fingerprint.hexdigest()


class JointTrainer:
    def __init__(self, cfg: dict, *, rank: int, local_rank: int, world_size: int,
                 joint_set, wm_set, validation_set, stats: dict, dataset_fingerprint: str,
                 smoke: bool = False):
        self.cfg, self.rank, self.world_size = cfg, rank, world_size
        self.device = torch.device(f"cuda:{local_rank}")
        self.joint_set, self.wm_set, self.validation_set = joint_set, wm_set, validation_set
        self.root = Path(cfg["output_root"]).expanduser().resolve() / ("smoke" if smoke else "exp1")
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_hash = _hash_config(cfg, dataset_fingerprint, world_size)
        self.next_epoch = self.next_step_in_epoch = self.global_step = self.sequence = 0
        self.batch_size = int(cfg["batch_size_per_gpu"])
        self.joint_micro = int(cfg["joint_microbatches_per_step"])
        self.wm_micro = int(cfg["wm_microbatches_per_step"])
        self.joint_weight = float(cfg["joint_stream_weight"])
        self.wm_weight = float(cfg["wm_only_stream_weight"])
        if self.batch_size < 1 or self.joint_micro < 1 or self.wm_micro < 1:
            raise ValueError("Batch/microbatch devono essere positivi")
        if self.joint_weight <= 0 or self.wm_weight <= 0:
            raise ValueError("I pesi dei due stream devono essere positivi")
        checkpoint = latest_checkpoint(self.root)
        source = (checkpoint / "pretrained_model" if checkpoint
                  else Path(cfg["pretrained_path"]).expanduser().resolve())
        policy = load_joint_policy(str(source), local_rank)
        policy.config.repeated_diffusion_steps = int(cfg["repeated_diffusion_steps"])
        self.pre, self.post = build_processors(policy.config, stats)
        # Same MIN_MAX -> inverse MIN_MAX round-trip used by the prior AH trainer.
        # Catch action stats / processor misconfiguration before any optimizer step.
        probe = make_batch(joint_set, [0], self.device)
        raw_action = probe["action"][:, 0, :].detach().cpu().clone()
        normalized_probe = normalize_joint_batch(probe, self.pre)
        reconstructed = self.post(normalized_probe["action"][:, 0, :]).cpu()
        if not torch.allclose(reconstructed, raw_action, atol=2e-4, rtol=2e-4):
            raise ValueError("MIN_MAX: roundtrip action pre/postprocessor fallito")
        model = policy.model
        self.param_groups = [
            {"params": [p for p in model.qwen.parameters() if p.requires_grad],
             "lr": float(cfg["qwen_learning_rate"]), "name": "qwen"},
            {"params": [p for p in model.video_predictor.parameters() if p.requires_grad],
             "lr": float(cfg["predictor_learning_rate"]), "name": "world_predictor"},
            {"params": [p for p in model.action_model.parameters() if p.requires_grad],
             "lr": float(cfg["action_head_learning_rate"]), "name": "action_head"},
        ]
        self.params = [p for group in self.param_groups for p in group["params"]]
        if len(set(id(p) for p in self.params)) != len(self.params):
            raise ValueError("Parametro trainabile presente in più optimizer groups")
        self.optimizer = torch.optim.AdamW(
            self.param_groups, betas=policy.config.optimizer_betas,
            eps=policy.config.optimizer_eps,
            weight_decay=float(cfg["weight_decay"]),
        )
        # LR horizon is independent of real epochs and of Slurm walltime.
        warmup = int(cfg["warmup_steps"])
        minimum = float(cfg["min_lr_factor"])
        decay_steps = int(cfg["lr_decay_steps"])
        lr_schedule = str(cfg["lr_schedule"])

        def multiplier(step):
            if warmup > 0 and step < warmup:
                return (step + 1) / warmup
            if lr_schedule == "warmup_constant":
                return 1.0
            progress = min(1.0, max(0.0, (step - warmup) / max(1, decay_steps - warmup)))
            return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, multiplier)
        self.ddp = DDP(policy, device_ids=[local_rank], output_device=local_rank,
                       broadcast_buffers=False, find_unused_parameters=True)
        self.optimizer.zero_grad(set_to_none=True)
        if checkpoint:
            self._resume(checkpoint)
        self._set_training_modes()
        if self.rank == 0:
            info = {"model_init": str(source), "resume_epoch": self.next_epoch,
                    "optimizer_step": self.global_step,
                    "trainable_parameters": {g["name"]: sum(p.numel() for p in g["params"])
                                             for g in self.param_groups},
                    "train_joint_windows": len(joint_set), "train_wm_windows": len(wm_set),
                    "validation_windows": len(validation_set), "steps_per_epoch": self.steps_per_epoch(),
                    "sampling": "full_coverage", "seed_same_every_rank": cfg["seed"]}
            print(json.dumps(info, ensure_ascii=False), flush=True)

    def steps_per_epoch(self):
        joint_group = self.world_size * self.batch_size * self.joint_micro
        wm_group = self.world_size * self.batch_size * self.wm_micro
        return max(math.ceil(len(self.joint_set) / joint_group),
                   math.ceil(len(self.wm_set) / wm_group))

    def _set_training_modes(self):
        self.ddp.train()
        # The target V-JEPA2 encoder is fixed even while the other modules train.
        self.ddp.module.model.video_encoder.eval()
        if self.ddp.module.model.action_model.state_encoder is not None:
            self.ddp.module.model.action_model.state_encoder.eval()
        if self.ddp.module.config.causal_world_model_context is not True:
            raise RuntimeError("Future leakage: causal_world_model_context non attivo")

    def _group_backward(self, dataset, group, *, stream_weight: float, supervision: str):
        global_micro = self.world_size * self.batch_size
        if len(group) % global_micro != 0:
            raise ValueError("Il sampler deve fornire microbatch globali completi")
        metrics = defaultdict(float)
        for micro in range(len(group) // global_micro):
            left = micro * global_micro + self.rank * self.batch_size
            indices = group[left:left + self.batch_size]
            batch = make_batch(dataset, indices, self.device)
            if supervision == "joint":
                batch = normalize_joint_batch(batch, self.pre)
            # Each backward synchronizes DDP: robust to unused DiT params in
            # WM-only passes. Do NOT use no_sync blindly with dynamic branches.
            losses, logs = self.ddp(batch, reduction="none")
            if losses.shape != (self.batch_size,):
                raise ValueError(f"Per-window loss attesa [{self.batch_size}], ottenuta {losses.shape}")
            if not torch.isfinite(losses).all():
                raise FloatingPointError(f"Loss {supervision} non finita")
            scale = stream_weight * self.world_size / len(group)
            (losses.sum() * scale).backward()
            metrics["total"] += float(losses.detach().sum())
            for key, value in logs.items():
                metrics[key] += float(value) * self.batch_size
        metrics["samples"] = len(group) // self.world_size
        return metrics

    def train_step(self, joint_indices: list[int], wm_indices: list[int]) -> dict:
        self._set_training_modes()
        jm = self._group_backward(self.joint_set, joint_indices,
                                  stream_weight=self.joint_weight, supervision="joint")
        wm = self._group_backward(self.wm_set, wm_indices,
                                  stream_weight=self.wm_weight, supervision="wm_only")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.params, float(self.cfg["grad_clip_norm"]), error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        return {"joint": dict(jm), "wm_only": dict(wm), "grad_norm": float(grad_norm)}

    def train_epoch(self, epoch: int, *, smoke: bool = False,
                    start_step: int = 0, on_step_end=None) -> tuple[dict, int, bool]:
        sampler = JointEpochSampler(
            self.joint_set, self.wm_set, seed=int(self.cfg["seed"]), epoch=epoch,
            world_size=self.world_size, batch_size_per_gpu=self.batch_size,
            joint_microbatches=self.joint_micro, wm_microbatches=self.wm_micro,
            max_steps=1 if smoke else None,
        )
        if not 0 <= start_step < len(sampler):
            raise ValueError(f"Resume offset={start_step}, steps_per_epoch={len(sampler)}")
        if self.rank == 0 and not smoke:
            print(f"[REAL EPOCH] epoca={epoch+1}, optimizer_steps={len(sampler)}, "
                  f"joint_windows={len(self.joint_set)}, wm_windows={len(self.wm_set)}, "
                  f"global_joint_per_step={sampler.joint_group_size}, "
                  f"global_wm_per_step={sampler.wm_group_size}, "
                  f"resume_offset={start_step}", flush=True)
        accum = defaultdict(float)
        stopped = False
        last_step = start_step
        sampled_sources = {"joint": Counter(), "wm_only": Counter()}
        for i, (ji, wi) in enumerate(sampler, 1):
            # RNG of JointEpochSampler is independent of torch/global RNG; all
            # ranks re-create the SAME sequence then skip already-trained steps.
            if i <= start_step:
                continue
            if self.rank == 0:
                for kind, dataset, indices in (("joint", self.joint_set, ji),
                                               ("wm_only", self.wm_set, wi)):
                    sampled_sources[kind].update(
                        dataset.episodes[dataset.windows[j].episode_index].source
                        for j in indices)
            outcome = self.train_step(ji, wi)
            for kind in ("joint", "wm_only"):
                for k, value in outcome[kind].items():
                    accum[f"{kind}/{k}"] += float(value)
            if self.rank == 0 and self.global_step % int(self.cfg["log_every_steps"]) == 0:
                print(f"Epoch={epoch+1} step={self.global_step}: "
                      f"joint={outcome['joint']['total']/outcome['joint']['samples']:.6g} "
                      f"wm={outcome['wm_only']['total']/outcome['wm_only']['samples']:.6g} "
                      f"grad_norm={outcome['grad_norm']:.5g} "
                      f"lr={[round(g['lr'], 9) for g in self.optimizer.param_groups]}", flush=True)
            last_step = i
            if on_step_end is not None and on_step_end(i, len(sampler)):
                stopped = True
                break
        # Local metric sums -> global sums, sample count as global count.
        names = sorted(accum)
        vector = torch.tensor([accum[k] for k in names], dtype=torch.float64, device=self.device)
        dist.all_reduce(vector, op=dist.ReduceOp.SUM)
        reduced = dict(zip(names, vector.tolist()))
        joint_n = reduced["joint/samples"]
        wm_n = reduced["wm_only/samples"]
        return ({"joint_mean_loss": reduced["joint/total"] / joint_n,
                 "joint_mean_action_loss": reduced["joint/action_loss"] / joint_n,
                 "joint_mean_world_model_loss_weighted": reduced["joint/wm_loss"] / joint_n,
                 "wm_only_mean_loss": reduced["wm_only/total"] / wm_n,
                 "steps": last_step - start_step,
                 "samples_by_source": {k: dict(v) for k, v in sampled_sources.items()} if self.rank == 0 else {}},
                last_step, stopped)

    @torch.no_grad()
    def validate(self, *, limit: int | None = None) -> dict:
        """Validation su soli episodi merged (joint), senza oversampling."""
        self.ddp.eval()
        self.ddp.module.model.video_encoder.eval()
        sample_count = min(len(self.validation_set), limit) if limit else len(self.validation_set)
        totals = torch.zeros(4, dtype=torch.float64, device=self.device)
        per_task = defaultdict(lambda: [0.0, 0])
        wm_weight = self.ddp.module.config.world_model_loss_weight
        if wm_weight <= 0:
            raise ValueError("world_model_loss_weight deve essere positivo")
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.manual_seed(int(self.cfg["seed"]))
            torch.cuda.manual_seed(int(self.cfg["seed"]))
            for base in range(self.rank, sample_count, self.world_size):
                batch = make_batch(self.validation_set, [base], self.device)
                batch = normalize_joint_batch(batch, self.pre)
                policy = self.ddp.module
                output = policy.model.forward(
                    **policy._prepare_model_inputs(batch, training=True), reduction="none")
                action = float(output["action_loss"].mean())
                wm_raw = float(output["wm_loss"].mean()) / float(wm_weight)
                loss = action + float(wm_weight) * wm_raw
                totals += torch.tensor([action, wm_raw, loss, 1.0],
                                       dtype=torch.float64, device=self.device)
                tid = self.validation_set.episodes[
                    self.validation_set.windows[base].episode_index].task_id
                if tid is not None:
                    per_task[tid][0] += action
                    per_task[tid][1] += 1
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, dict(per_task))
        by_task = defaultdict(lambda: [0.0, 0])
        for entry in gathered:
            for tid, (loss_sum, count) in entry.items():
                by_task[tid][0] += loss_sum
                by_task[tid][1] += count
        n = max(1, int(totals[3].item()))
        return {"action_loss": float(totals[0]) / n,
                "world_model_loss_raw": float(totals[1]) / n,
                "total_loss": float(totals[2]) / n,
                "action_macro_task_loss": (sum(x[0] / x[1] for x in by_task.values()) /
                                           max(1, len(by_task))),
                "action_by_task": {f"{tid:02d}": s / c for tid, (s, c) in sorted(by_task.items())},
                "windows": n}

    def save(self, next_epoch: int, *, step_in_epoch: int = 0) -> Path | None:
        rng = [None] * self.world_size
        dist.all_gather_object(rng, _rng_state())
        dist.barrier()
        result = None
        if self.rank == 0:
            seq = self.sequence + 1
            target = oldest_slot(self.root)
            temp = Path(tempfile.mkdtemp(dir=self.root, prefix=".incomplete_"))
            try:
                esporta(self.ddp.module, self.pre, self.post, temp / "pretrained_model")
                torch.save({"optimizer": self.optimizer.state_dict(),
                            "scheduler": self.scheduler.state_dict(), "rng": rng},
                           temp / "trainer_state.pt")
                (temp / "metadata.json").write_text(json.dumps({
                    "format_version": CHECKPOINT_FORMAT,
                    "sequence": seq, "next_epoch": next_epoch,
                    "step_in_epoch": step_in_epoch,
                    "global_step": self.global_step, "config_hash": self.config_hash,
                    "world_size": self.world_size,
                }, indent=2) + "\n")
                if target.exists():
                    shutil.rmtree(target)
                os.replace(temp, target)
                self.sequence = seq
                result = target
            finally:
                if temp.exists():
                    shutil.rmtree(temp)
        dist.barrier()
        return result

    def _resume(self, checkpoint: Path) -> None:
        meta = json.loads((checkpoint / "metadata.json").read_text())
        if meta.get("config_hash") != self.config_hash or meta.get("world_size") != self.world_size:
            raise ValueError("Resume incoerente con config/dataset/world_size")
        saved = torch.load(checkpoint / "trainer_state.pt", map_location="cpu", weights_only=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        _restore_rng(saved["rng"][self.rank])
        self.next_epoch = int(meta["next_epoch"])
        self.next_step_in_epoch = int(meta.get("step_in_epoch", 0))
        self.global_step = int(meta["global_step"])
        self.sequence = int(meta["sequence"])
        if self.rank == 0:
            print(f"RESUME: {checkpoint}, epoca={self.next_epoch}, "
                  f"offset={self.next_step_in_epoch}, step={self.global_step}", flush=True)

    def write_metrics(self, row: dict) -> None:
        if self.rank == 0:
            with (self.root / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)
