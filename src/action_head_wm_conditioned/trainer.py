"""Real-epoch 4-GPU DDP training: same E1-E4 sampler, loss, optimizer, validation.

This extends the action_head_embedding trainer ONLY for historical video and frozen
WM predictions. Save/resume can occur mid *real* epoch without re-shuffling or
creating virtual epochs. No per-step BF16-update diagnostics in production.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP

from action_head.processors import esporta
from vla_jepa_offline.dataset import TRAIN_TASKS
from vla_jepa_offline.trainer import _rng_state, _restore_rng
from .dataset import ObservedPairActionDataset, observed_pair_collate, VIDEO_BATCH_KEY
from .policy import WMPredictiveFlowMatchingLoss

STAGE = "action_head_wm_conditioned"
CHECKPOINT_FORMAT = 1


def valid_slots(root: Path):
    valid = []
    for name in ("checkpoint_A", "checkpoint_B"):
        directory = root / name
        required = ("metadata.json", "trainer_state.pt", "pretrained_model/config.json",
                    "pretrained_model/model.safetensors")
        if not all((directory / entry).is_file() for entry in required):
            continue
        try:
            meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            if meta.get("format_version") == CHECKPOINT_FORMAT and meta.get("stage") == STAGE:
                valid.append((int(meta["sequence"]), directory))
        except (ValueError, KeyError, TypeError):
            continue
    return valid


def ultimo_checkpoint(root):
    return max(valid_slots(Path(root)), default=(0, None))[1]


def _next_slot(root):
    valid = valid_slots(root)
    good = {path for _, path in valid}
    for name in ("checkpoint_A", "checkpoint_B"):
        path = root / name
        if path not in good:
            return path
    return min(valid)[1]


class Trainer:
    def __init__(self, cfg, policy, pre, post, train, val, stats, rank, local_rank,
                 world_size, *, smoke=False, latest=None):
        self.cfg, self.rank, self.world_size = cfg, rank, world_size
        self.device = torch.device("cuda", local_rank)
        self.pre, self.post, self.stats = pre, post, stats
        self.root = Path(cfg["output_root"]) / ("smoke" if smoke else "")
        self.root.mkdir(parents=True, exist_ok=True)
        self.epoch_start = self.step_in_epoch = self.step = self.sequence = 0
        self.local_epoch_loss_sum = 0.0
        self.pending_validation = None
        self.last_slot = None
        self.smoke_mode = False
        self.started = time.monotonic()
        self.train_set = ObservedPairActionDataset(train)
        self.val_set = ObservedPairActionDataset(val)
        self.batch_size = int(cfg["batch_size"])
        self.accum = int(cfg["grad_accum"])
        if world_size * self.batch_size != len(TRAIN_TASKS):
            raise ValueError("4 GPUs × batch_size must equal 12 training tasks")
        if self.accum < 1:
            raise ValueError("grad_accum must be positive")
        self.max_frame_task = max(self.train_set.conteggi_task().values())
        self.steps_per_epoch = math.ceil(self.max_frame_task / self.accum)
        self.global_batch = len(TRAIN_TASKS) * self.accum

        self.wrapper = WMPredictiveFlowMatchingLoss(
            policy, gradient_checkpointing=bool(cfg["qwen_gradient_checkpointing"])
        )
        head = policy.model.action_model
        head_params = [p for p in head.parameters() if p.requires_grad]
        embedding_param = self.wrapper.embodied_embedding
        self.params = head_params + [embedding_param]
        self.optimizer = torch.optim.AdamW(
            [{"params": head_params, "lr": float(cfg["learning_rate"]), "name": "dit"},
             {"params": [embedding_param], "lr": float(cfg["embedding_learning_rate"]),
              "name": "embodiment"}],
            betas=(0.9, 0.95), eps=1e-8, weight_decay=float(cfg["weight_decay"]),
        )
        total = self.steps_per_epoch * int(cfg["epochs"])
        warmup = int(cfg["warmup_steps"])

        def cosine_lambda(max_lr, min_lr):
            ratio = min_lr / max_lr

            def value(step):
                if step < warmup:
                    return (step + 1) / max(1, warmup)
                progress = min(1.0, (step - warmup) / max(1, total - warmup))
                return ratio + (1.0 - ratio) * (1 + math.cos(math.pi * progress)) / 2
            return value

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            [cosine_lambda(float(cfg["learning_rate"]), float(cfg["min_learning_rate"])),
             cosine_lambda(float(cfg["embedding_learning_rate"]),
                           float(cfg["embedding_min_learning_rate"]))],
        )
        self.ddp = DDP(self.wrapper, device_ids=[local_rank], output_device=local_rank,
                       broadcast_buffers=False, find_unused_parameters=False)
        self.optimizer.zero_grad(set_to_none=True)
        if latest is not None:
            self.resume(Path(latest))
        if rank == 0:
            print(json.dumps({
                "stage": STAGE, "loaded_from": str(latest or cfg["pretrained_path"]),
                "resume_epoch": self.epoch_start, "step_in_epoch": self.step_in_epoch,
                "global_step": self.step,
                "trainable_dit": sum(p.numel() for p in head_params),
                "trainable_embodiment": embedding_param.numel(),
                "embodiment_dtype": str(embedding_param.dtype),
                "train_original_frames": len(self.train_set),
                "validation_frames": len(self.val_set),
                "steps_per_real_epoch": self.steps_per_epoch,
                "balanced_frames_per_real_epoch": 12 * self.max_frame_task,
                "world_model_trainable": 0,
                "dataset": cfg["dataset_root"],
            }, ensure_ascii=False), flush=True)

    def _batch(self, indices, dataset):
        raw = observed_pair_collate([dataset[i] for i in indices])
        video = raw.pop(VIDEO_BATCH_KEY)
        processed = self.pre(raw)     # EXACT existing E1-E4 LeRobot preprocessing
        processed[VIDEO_BATCH_KEY] = video.to(self.device, non_blocking=True)
        return processed

    def _optimizer_step(self, group):
        micro_global = len(TRAIN_TASKS)
        num_micro = len(group) // micro_global
        local_sum = 0.0
        for micro in range(num_micro):
            begin = micro * micro_global + self.rank * self.batch_size
            indices = group[begin:begin + self.batch_size]
            context = nullcontext() if micro == num_micro - 1 else self.ddp.no_sync()
            with context:
                sample_losses = self.ddp(self._batch(indices, self.train_set))
                micro_sum = sample_losses.sum()
                (micro_sum * (self.world_size / len(group))).backward()
            local_sum += float(micro_sum.detach())

        # No numerical-update diagnostics in the real loop. Smoke only.
        if self.smoke_mode:
            emb = self.ddp.module.embodied_embedding
            grad = emb.grad
            self.smoke_grad_norm = (float(torch.linalg.vector_norm(grad.float()))
                                    if grad is not None else None)
            self.smoke_before = emb.detach().clone()
        torch.nn.utils.clip_grad_norm_(self.params, float(self.cfg["grad_clip_norm"]),
                                       error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        if self.smoke_mode:
            delta = self.ddp.module.embodied_embedding.detach() - self.smoke_before
            self.smoke_update_norm = float(torch.linalg.vector_norm(delta.float()))
            self.smoke_changed = int(torch.count_nonzero(delta))
            self.smoke_total = delta.numel()
        return local_sum

    def _time_limit_reached(self):
        reached = torch.zeros(1, dtype=torch.int32, device=self.device)
        if self.rank == 0 and time.monotonic() - self.started >= 60 * float(self.cfg["max_runtime_minutes"]):
            reached.fill_(1)
        dist.broadcast(reached, src=0)
        return bool(reached.item())

    def real_epoch(self, epoch, *, one_step=False):
        """One deterministic full frame-based epoch; resume by exact optimizer-step offset.

        The original epoch_indices(seed, epoch) is unchanged. Every original
        timestep occurs once; minority tasks are oversampled as in E1-E4.
        """
        self.ddp.train()
        order = self.train_set.epoch_indices(int(self.cfg["seed"]), epoch)
        n_steps = math.ceil(len(order) / self.global_batch)
        if n_steps != self.steps_per_epoch:
            raise RuntimeError("Real epoch size changed since constructing scheduler")
        if self.rank == 0:
            print(f"[WM-AH REAL EPOCH] epoch={epoch+1} original_frames={len(self.train_set)} "
                  f"balanced_frames={len(order)} steps={n_steps} "
                  f"resume_step_in_epoch={self.step_in_epoch}", flush=True)
        start = self.step_in_epoch
        for index in range(start, n_steps):
            begin = index * self.global_batch
            group = order[begin:begin + self.global_batch]
            self.local_epoch_loss_sum += self._optimizer_step(group)
            self.step_in_epoch = index + 1
            if self.rank == 0 and self.step % int(self.cfg["log_every"]) == 0:
                print(f"epoch={epoch+1} step={self.step} "
                      f"lr_DiT={self.optimizer.param_groups[0]['lr']:.3g} "
                      f"lr_embedding={self.optimizer.param_groups[1]['lr']:.3g}", flush=True)
            if one_step:
                micro_total = torch.tensor([self.local_epoch_loss_sum], dtype=torch.float64,
                                           device=self.device)
                dist.all_reduce(micro_total)
                return float(micro_total.item() / len(group)), False
            # Real mid-epoch checkpoints; no new/artificial epoch is created.
            periodic = (self.step % int(self.cfg["checkpoint_every_steps"]) == 0)
            # Check budget once per 10 steps; all ranks make the same decision.
            stop = (self.step % 10 == 0 and self._time_limit_reached())
            if index + 1 < n_steps:
                if periodic or stop:
                    self.save(next_epoch=epoch, step_in_epoch=self.step_in_epoch)
                if stop:
                    if self.rank == 0:
                        print("[WM-AH TIME STOP] Partial real epoch persisted; resume will continue "
                              f"at exact epoch={epoch+1} offset={self.step_in_epoch}", flush=True)
                    return None, True
        global_total = torch.tensor([self.local_epoch_loss_sum], dtype=torch.float64,
                                    device=self.device)
        dist.all_reduce(global_total)
        # Every balanced sample appears in exactly one optimizer-step group.
        mean = float(global_total.item() / len(order))
        self.epoch_start = epoch + 1
        self.step_in_epoch = 0
        self.local_epoch_loss_sum = 0.0
        # Save BEFORE potentially long full validation; never lose completed real epoch.
        self.save(next_epoch=epoch + 1, step_in_epoch=0,
                  pending_validation={"epoch": epoch + 1, "train_loss": mean})
        return mean, False

    @torch.no_grad()
    def validation(self, *, max_batches=None):
        self.ddp.eval()
        sums = torch.zeros(len(TRAIN_TASKS), dtype=torch.float64, device=self.device)
        counts = torch.zeros(len(TRAIN_TASKS), dtype=torch.float64, device=self.device)
        to_pos = {task: i for i, task in enumerate(TRAIN_TASKS)}
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.manual_seed(int(self.cfg["seed"]))
            torch.cuda.manual_seed(int(self.cfg["seed"]))
            for batch_no, begin in enumerate(range(self.rank * self.batch_size,
                              len(self.val_set), self.world_size * self.batch_size)):
                if max_batches is not None and batch_no >= max_batches:
                    break
                indices = list(range(begin, min(begin + self.batch_size, len(self.val_set))))
                losses = self.ddp.module(self._batch(indices, self.val_set))
                for pos, sample_index in enumerate(indices):
                    episode_idx, _ = self.val_set.indici[sample_index]
                    task = self.val_set.episodes[episode_idx].task_id
                    j = to_pos[task]
                    sums[j] += losses[pos].double()
                    counts[j] += 1
        dist.all_reduce(sums)
        dist.all_reduce(counts)
        averages = sums / counts.clamp_min(1)
        valid = counts > 0
        macro = averages[valid].mean() if valid.any() else torch.zeros((), device=self.device)
        return {
            "macro_task_loss": float(macro),
            "frame_weighted_loss": float(sums.sum() / counts.sum().clamp_min(1)),
            "by_task": {f"{task:02d}": float(averages[i])
                        for i, task in enumerate(TRAIN_TASKS) if counts[i] > 0},
            "sample_count": int(counts.sum().item()),
        }

    def save(self, next_epoch, step_in_epoch, *, pending_validation=None):
        # Checkpoint optimizer step boundary only (no unsaved gradient accumulation).
        rng = [None] * self.world_size
        progress = [None] * self.world_size
        dist.all_gather_object(rng, _rng_state())
        dist.all_gather_object(progress, {"local_epoch_loss_sum": self.local_epoch_loss_sum})
        dist.barrier()
        if self.rank == 0:
            sequence = self.sequence + 1
            target = _next_slot(self.root)
            temp = Path(tempfile.mkdtemp(dir=self.root, prefix=".incomplete_"))
            try:
                wrapper = self.ddp.module
                wrapper.synchronize_export_embedding()
                # World Predictor AND V-JEPA2 remain part of the exported policy.
                esporta(wrapper.policy, self.pre, self.post, temp / "pretrained_model")
                torch.save({
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "rng": rng, "progress": progress,
                    "embodiment_bf16": wrapper.embodied_embedding.detach().cpu().clone(),
                }, temp / "trainer_state.pt")
                metadata = {
                    "format_version": CHECKPOINT_FORMAT, "stage": STAGE,
                    "sequence": sequence, "next_epoch": int(next_epoch),
                    "step_in_epoch": int(step_in_epoch), "step": self.step,
                    "fingerprint": self.stats["fingerprint"], "config": self.cfg,
                    "world_size": self.world_size, "embodied_token_id": wrapper.token_id,
                    "source_wm_checkpoint": self.cfg["pretrained_path"],
                    "real_epoch_original_frames": len(self.train_set),
                    "real_epoch_balanced_frames": 12 * self.max_frame_task,
                    "validation_pending": pending_validation,
                }
                (temp / "metadata.json").write_text(json.dumps(metadata, indent=2))
                if target.exists():
                    shutil.rmtree(target)
                os.replace(temp, target)
                self.sequence = sequence
                self.last_slot = target
                print(f"[WM-AH CHECKPOINT] epoch={next_epoch} offset={step_in_epoch} "
                      f"step={self.step} sequence={sequence} path={target}", flush=True)
            finally:
                if temp.exists():
                    shutil.rmtree(temp)
        self.pending_validation = pending_validation
        dist.barrier()

    def record_validation(self, validation):
        """Record full validation for the completed real epoch; supports deferred resume.

        A completed epoch is checkpointed before long validation, and if the
        7h budget runs out, next job validates that SAME checkpoint first.
        """
        if self.pending_validation is None:
            raise RuntimeError("There is no completed epoch pending validation")
        epoch = int(self.pending_validation["epoch"])
        train_loss = float(self.pending_validation["train_loss"])
        if self.rank == 0:
            report = {"stage": STAGE, "epoch": epoch, "step": self.step,
                      "train_loss": train_loss,
                      "val_macro_task_loss": validation["macro_task_loss"],
                      "val_frame_weighted_loss": validation["frame_weighted_loss"],
                      "val_by_task": validation["by_task"]}
            # Save the result to the checkpoint before updating metrics.jsonl.
            # If interrupted after metadata update the record can be recovered.
            path = self.last_slot / "metadata.json"
            meta = json.loads(path.read_text(encoding="utf-8"))
            meta["validation_pending"] = None
            meta["last_validation"] = report
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta, indent=2))
            os.replace(tmp, path)
            with (self.root / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(report) + "\n")
            print(json.dumps(report), flush=True)
        dist.barrier()
        self.pending_validation = None

    def resume(self, checkpoint):
        meta = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
        if (meta["fingerprint"] != self.stats["fingerprint"] or
            meta["config"] != self.cfg or meta["world_size"] != self.world_size or
            meta["stage"] != STAGE or meta["embodied_token_id"] != self.ddp.module.token_id):
            raise ValueError("Resume incompatible with dataset/config/world size/token ID")
        weights = load_file(checkpoint / "pretrained_model/model.safetensors", device="cpu")
        self.ddp.module.policy.load_state_dict(weights, strict=True)
        training = torch.load(checkpoint / "trainer_state.pt", map_location="cpu", weights_only=True)
        self.ddp.module.restore_trainable_embedding(training["embodiment_bf16"])
        self.optimizer.load_state_dict(training["optimizer"])
        self.scheduler.load_state_dict(training["scheduler"])
        _restore_rng(training["rng"][self.rank])
        self.local_epoch_loss_sum = float(training["progress"][self.rank]["local_epoch_loss_sum"])
        self.epoch_start = int(meta["next_epoch"])
        self.step_in_epoch = int(meta["step_in_epoch"])
        self.step = int(meta["step"])
        self.sequence = int(meta["sequence"])
        self.pending_validation = meta.get("validation_pending")
        self.last_slot = checkpoint
        if self.rank == 0:
            print(f"[WM-AH RESUME] epoch={self.epoch_start+1} "
                  f"offset={self.step_in_epoch} global_step={self.step} "
                  f"checkpoint={checkpoint}", flush=True)
