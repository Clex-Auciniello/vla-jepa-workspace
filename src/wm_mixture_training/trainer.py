"""DDP trainer: Qwen + World Predictor, no Action Head forward, WM loss raw.

Vere epoche full-coverage. Resume esatto in mezzo all'epoca per optimizer
step; A/B slots sostituiscono soltanto il checkpoint precedente piu' vecchio.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from action_head.processors import esporta
from joint_training.policy import build_processors
from vla_jepa_offline.trainer import _rng_state, _restore_rng

from .batch_builder import make_batch
from .policy import load_wm_policy
from .sampler import WMFullEpochSampler

WM_CHECKPOINT_FORMAT = 2


def valid_slots(root: Path) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for name in ("checkpoint_A", "checkpoint_B"):
        path = root / name
        if not all((path / f).is_file() for f in (
            "metadata.json", "trainer_state.pt",
            "pretrained_model/config.json", "pretrained_model/model.safetensors"
        )):
            continue
        try:
            meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            if (meta.get("format_version") == WM_CHECKPOINT_FORMAT
                    and meta.get("training_mode") == "wm_mixture_only"):
                found.append((int(meta["sequence"]), path))
        except (ValueError, KeyError, TypeError):
            continue
    return found


def latest_checkpoint(root: Path) -> Path | None:
    return max(valid_slots(root), default=(0, None))[1]


def oldest_slot(root: Path) -> Path:
    slots = valid_slots(root)
    good_paths = {p for _, p in slots}
    for name in ("checkpoint_A", "checkpoint_B"):
        path = root / name
        if path not in good_paths:
            return path
    return min(slots)[1]


def config_hash(cfg: dict, fingerprint: str, world_size: int) -> str:
    data = json.dumps(cfg, sort_keys=True).encode() + fingerprint.encode()
    data += f"world_size={world_size};training_mode=wm_mixture_only".encode()
    return hashlib.sha256(data).hexdigest()


class WMTrainer:
    def __init__(self, cfg: dict, *, rank: int, local_rank: int,
                 world_size: int, train_set, validation_set,
                 action_stats: dict, dataset_fingerprint: str, smoke: bool = False):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(f"cuda:{local_rank}")
        self.train_set = train_set
        self.validation_set = validation_set
        self.batch_size = int(cfg["batch_size_per_gpu"])
        self.accum = int(cfg["gradient_accumulation_steps"])
        if self.batch_size <= 0 or self.accum <= 0:
            raise ValueError("batch_size_per_gpu e accumulation devono essere positivi")
        # Checkpoint WM indipendenti dagli slot del joint training.
        self.root = Path(cfg["output_root"]).expanduser().resolve() / ("smoke" if smoke else "wm_only")
        self.root.mkdir(parents=True, exist_ok=True)
        self.hash = config_hash(cfg, dataset_fingerprint, world_size)
        self.next_epoch = self.next_step_in_epoch = self.global_step = self.sequence = 0
        checkpoint = latest_checkpoint(self.root)
        source = (checkpoint / "pretrained_model" if checkpoint else
                  Path(cfg["pretrained_path"]).expanduser().resolve())
        policy = load_wm_policy(str(source), local_rank)
        # Questo NON entra nel training WM: esportiamo il processor per rendere
        # il checkpoint utilizzabile nel successivo stadio di Action Head.
        self.pre, self.post = build_processors(policy.config, action_stats)
        model = policy.model
        self.groups = [
            {"name": "qwen", "params": [p for p in model.qwen.parameters() if p.requires_grad],
             "lr": float(cfg["qwen_learning_rate"])},
            {"name": "world_predictor",
             "params": [p for p in model.video_predictor.parameters() if p.requires_grad],
             "lr": float(cfg["predictor_learning_rate"])},
        ]
        if any(not group["params"] for group in self.groups):
            raise RuntimeError("Nessun parametro addestrabile in Qwen o World Predictor")
        self.params = [param for group in self.groups for param in group["params"]]
        all_trainable = [p for p in policy.parameters() if p.requires_grad]
        if (len(self.params) != len(all_trainable)
                or set(map(id, self.params)) != set(map(id, all_trainable))):
            raise RuntimeError("Parametri addestrabili esterni ai due moduli Qwen/WM")
        self.optimizer = torch.optim.AdamW(
            self.groups, betas=policy.config.optimizer_betas,
            eps=policy.config.optimizer_eps, weight_decay=float(cfg["weight_decay"])
        )
        warmup = int(cfg["warmup_steps"])
        decay = int(cfg["lr_decay_steps"])
        minimum = float(cfg["min_lr_factor"])
        schedule = str(cfg["lr_schedule"])

        def multiplier(step):
            if warmup and step < warmup:
                return (step + 1) / warmup
            if schedule == "warmup_constant":
                return 1.0
            progress = max(0., min(1., (step - warmup) / max(1, decay - warmup)))
            return minimum + 0.5 * (1. - minimum) * (1. + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, multiplier)
        # lm_head Qwen e altri parametri del modello non sono usati nel WM forward.
        self.ddp = DDP(policy, device_ids=[local_rank], output_device=local_rank,
                       broadcast_buffers=False, find_unused_parameters=True)
        self.optimizer.zero_grad(set_to_none=True)
        if checkpoint:
            self._resume(checkpoint)
        self._set_training_modes()
        if rank == 0:
            print(json.dumps({"init_from": str(source), "resume_epoch": self.next_epoch,
                              "resume_step_in_epoch": self.next_step_in_epoch,
                              "optimizer_step": self.global_step,
                              "trainable_parameters": {g["name"]: sum(p.numel() for p in g["params"])
                                                       for g in self.groups},
                              "frozen_action_head": True,
                              "frozen_video_encoder": True,
                              "train_windows": len(train_set),
                              "validation_windows": len(validation_set),
                              "steps_per_epoch": self.steps_per_epoch(),
                              "global_batch": self.global_batch_size(), "seed": cfg["seed"]},
                             ensure_ascii=False), flush=True)

    def global_batch_size(self):
        return self.world_size * self.batch_size * self.accum

    def steps_per_epoch(self):
        return math.ceil(len(self.train_set) / self.global_batch_size())

    def _set_training_modes(self):
        self.ddp.train()
        self.ddp.module.model.video_encoder.eval()
        self.ddp.module.model.action_model.eval()
        if any(p.requires_grad for p in self.ddp.module.model.action_model.parameters()):
            raise RuntimeError("Action Head non congelata")
        if self.ddp.module.config.causal_world_model_context is not True:
            raise RuntimeError("Il fix causale del WM deve essere attivo")

    def train_step(self, group: list[int]) -> dict:
        self._set_training_modes()
        global_micro = self.world_size * self.batch_size
        if len(group) != self.global_batch_size():
            raise ValueError("Il sampler deve fornire un batch globale pieno")
        local_total = 0.
        for micro in range(self.accum):
            lo = micro * global_micro + self.rank * self.batch_size
            indices = group[lo:lo + self.batch_size]
            batch = make_batch(self.train_set, indices, self.device)
            # Esattamente il forward del vecchio training WM: NO action nel dict.
            context = self.ddp.no_sync() if micro < self.accum - 1 else nullcontext()
            with context:
                losses, logs = self.ddp(batch, reduction="none")
                if losses.shape != (self.batch_size,) or not torch.isfinite(losses).all():
                    raise FloatingPointError("WM loss non finita o dimensione errata")
                if "wm_loss" not in logs or "action_loss" in logs:
                    raise RuntimeError("È stata eseguita la DiT oppure manca la WM loss")
                local_total += float(losses.detach().sum())
                # DDP media i gradienti sui 4 rank: riporta la somma locale a
                # media globale sulle 32 finestre (NON due loss / due stream).
                (losses.sum() * self.world_size / len(group)).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.params, float(self.cfg["grad_clip_norm"]), error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        return {"local_loss_sum": local_total, "grad_norm": float(norm)}

    def train_epoch(self, epoch: int, *, start_step: int = 0,
                    smoke: bool = False, on_step_end=None):
        sampler = WMFullEpochSampler(
            len(self.train_set), seed=int(self.cfg["seed"]), epoch=epoch,
            world_size=self.world_size, batch_size_per_gpu=self.batch_size,
            gradient_accumulation_steps=self.accum, max_steps=1 if smoke else None)
        if not 0 <= start_step < len(sampler):
            raise ValueError(f"Resume offset {start_step} fuori dall'epoca di {len(sampler)} step")
        if self.rank == 0:
            print(f"[WM EPOCH] epoch={epoch + 1} windows={len(self.train_set)} "
                  f"steps={len(sampler)} padding={sampler.padded} "
                  f"resume_offset={start_step}", flush=True)
        local_sum = 0.
        count_steps = 0
        sources = Counter()
        stopped = False
        last_step = start_step
        for idx, group in enumerate(sampler, 1):
            if idx <= start_step:
                continue  # Stessa permutazione da seed+epoch; nessun replay del gradiente.
            outcome = self.train_step(group)
            local_sum += outcome["local_loss_sum"]
            count_steps += 1
            last_step = idx
            if self.rank == 0:
                sources.update(self.train_set.windows[j].episode.source for j in group)
            if self.rank == 0 and self.global_step % int(self.cfg["log_every_steps"]) == 0:
                # Valore stampato locale; la metrica finale e' aggregata su tutte le GPU.
                print(f"WM epoch={epoch + 1} optimizer_step={self.global_step} "
                      f"rank0_mean={outcome['local_loss_sum']/(self.batch_size*self.accum):.6g} "
                      f"grad_norm={outcome['grad_norm']:.6g} "
                      f"lr={[round(g['lr'], 9) for g in self.optimizer.param_groups]}",
                      flush=True)
            if on_step_end and on_step_end(idx, len(sampler)):
                stopped = True
                break
        reduction = torch.tensor([local_sum, float(count_steps * self.batch_size * self.accum)],
                                 device=self.device, dtype=torch.float64)
        dist.all_reduce(reduction, op=dist.ReduceOp.SUM)
        count = max(1.0, float(reduction[1]))
        return ({"mean_wm_loss": float(reduction[0]) / count,
                 "windows_seen_in_run": int(reduction[1]),
                 "optimizer_steps_in_run": count_steps,
                 "source_windows_in_run": dict(sources) if self.rank == 0 else {}},
                last_step, stopped)

    @torch.no_grad()
    def validate(self, *, limit: int | None = None) -> dict:
        self.ddp.eval()
        self.ddp.module.model.video_encoder.eval()
        self.ddp.module.model.action_model.eval()
        size = min(len(self.validation_set), limit) if limit else len(self.validation_set)
        sums = torch.zeros(2, dtype=torch.float64, device=self.device)
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.manual_seed(int(self.cfg["seed"]))
            torch.cuda.manual_seed(int(self.cfg["seed"]))
            # Possibili batch locali di dimensione <4 nella coda validation.
            for first in range(self.rank * self.batch_size, size,
                               self.world_size * self.batch_size):
                indices = list(range(first, min(first + self.batch_size, size)))
                batch = make_batch(self.validation_set, indices, self.device)
                policy = self.ddp.module
                losses, logs = policy(batch, reduction="none")
                if "action_loss" in logs:
                    raise RuntimeError("DiT non deve essere eseguita in validation")
                sums += torch.tensor([float(losses.sum()), len(indices)],
                                     dtype=torch.float64, device=self.device)
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        return {"world_model_loss_raw": float(sums[0] / sums[1]),
                "windows": int(sums[1].item())}

    def save(self, next_epoch: int, *, step_in_epoch: int = 0) -> Path | None:
        rng_states = [None] * self.world_size
        dist.all_gather_object(rng_states, _rng_state())
        dist.barrier()
        saved_path = None
        if self.rank == 0:
            sequence = self.sequence + 1
            target = oldest_slot(self.root)
            temporary = Path(tempfile.mkdtemp(dir=self.root, prefix=".incomplete_"))
            try:
                esporta(self.ddp.module, self.pre, self.post, temporary / "pretrained_model")
                torch.save({"optimizer": self.optimizer.state_dict(),
                            "scheduler": self.scheduler.state_dict(),
                            "rng": rng_states}, temporary / "trainer_state.pt")
                (temporary / "metadata.json").write_text(json.dumps({
                    "format_version": WM_CHECKPOINT_FORMAT,
                    "training_mode": "wm_mixture_only",
                    "sequence": sequence, "next_epoch": int(next_epoch),
                    "step_in_epoch": int(step_in_epoch),
                    "global_step": self.global_step, "config_hash": self.hash,
                    "world_size": self.world_size,
                }, indent=2) + "\n", encoding="utf-8")
                if target.exists():
                    shutil.rmtree(target)  # Cancella SOLO lo slot vecchio, mai l'ultimo valido.
                os.replace(temporary, target)
                saved_path = target
                self.sequence = sequence
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        dist.barrier()
        return saved_path

    def _resume(self, checkpoint: Path):
        meta = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
        if (meta["format_version"] != WM_CHECKPOINT_FORMAT
                or meta.get("training_mode") != "wm_mixture_only"
                or meta.get("config_hash") != self.hash
                or meta.get("world_size") != self.world_size):
            raise ValueError("Resume incoerente: dataset, config, rank o formato")
        state = torch.load(checkpoint / "trainer_state.pt", map_location="cpu", weights_only=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        _restore_rng(state["rng"][self.rank])
        self.next_epoch = int(meta["next_epoch"])
        self.next_step_in_epoch = int(meta.get("step_in_epoch", 0))
        self.global_step = int(meta["global_step"])
        self.sequence = int(meta["sequence"])
        if self.rank == 0:
            print(f"[WM RESUME] {checkpoint} epoch={self.next_epoch} "
                  f"offset={self.next_step_in_epoch} global_step={self.global_step}", flush=True)

    def write_metrics(self, row: dict):
        if self.rank == 0:
            with (self.root / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)
