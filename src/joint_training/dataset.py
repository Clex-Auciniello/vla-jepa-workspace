"""Indice di finestre per episodio, costruito dal manifest di mixture_training.

Le finestre non attraversano MAI i confini di un PKL. Il manifest (non il
nome della directory) sceglie la policy temporale:
  saved_starts      -> SOLO window_prompts originali, Exploration
  stride_only       -> stride 5, human
  stride_plus_final -> stride 5 + start finale, merged, rollout, Plays

Nessuna riscrittura di immagini/azioni e nessun padding temporale.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from vla_jepa_offline.dataset import _open_episode

OOD_TASKS = frozenset({0, 5, 10, 15})
FRONT = "observation.images.exterior_1_left"
GRIPPER = "observation.images.exterior_2_left"


@dataclass(frozen=True)
class Episode:
    path: str
    relative_path: str
    source: str
    split: str
    supervision: str
    task_id: int | None
    num_frames: int
    window_policy: str
    prompt_mode: str
    prompt: str | None
    saved_windows: tuple[tuple[int, str], ...] | None
    synthetic_terminal_extension: bool


@dataclass(frozen=True)
class Window:
    episode_index: int
    start: int
    prompt: str


def window_starts(n: int, *, window_size: int, stride: int, policy: str,
                  saved: tuple[tuple[int, str], ...] | None = None) -> list[int]:
    if n < window_size:
        raise ValueError(f"Episodio troppo corto: {n} frame, finestra={window_size}")
    if policy == "saved_starts":
        if not saved:
            raise ValueError("saved_starts senza window_prompts")
        starts = [start for start, _ in saved]
    elif policy in ("stride_only", "stride_plus_final"):
        starts = list(range(0, n - window_size + 1, stride))
        if policy == "stride_plus_final" and starts[-1] != n - window_size:
            starts.append(n - window_size)
    else:
        raise ValueError(f"window_policy non supportata: {policy}")
    if (not starts or len(starts) != len(set(starts))
            or starts != sorted(starts)
            or any(start < 0 or start + window_size > n for start in starts)):
        raise ValueError(f"Start delle finestre non validi: {starts}")
    return starts


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


class MixtureWindowDataset(Dataset):
    """Dataset di finestre robot_joint oppure wm_only (oppure validation)."""

    def __init__(self, episodes: list[Episode], *, window_size: int = 8,
                 stride: int = 5, action_horizon: int = 7):
        if window_size != 8 or stride != 5 or action_horizon != 7:
            raise ValueError("Configurazione originale VLA-JEPA: window=8, stride=5, chunk=7")
        self.episodes = episodes
        self.window_size = window_size
        self.stride = stride
        self.action_horizon = action_horizon
        self.windows: list[Window] = []
        self.by_source: dict[str, list[int]] = {}
        for ep_idx, ep in enumerate(episodes):
            starts = window_starts(ep.num_frames, window_size=window_size, stride=stride,
                                   policy=ep.window_policy, saved=ep.saved_windows)
            texts = dict(ep.saved_windows or ())
            for start in starts:
                prompt = texts[start] if ep.prompt_mode == "window_prompts" else ep.prompt
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"Prompt assente: {ep.path} start={start}")
                idx = len(self.windows)
                self.windows.append(Window(ep_idx, start, prompt))
                self.by_source.setdefault(ep.source, []).append(idx)
        if not self.windows:
            raise ValueError("Nessuna finestra valida per questo split")

    @staticmethod
    @lru_cache(maxsize=4)
    def _trajectory(path: str):
        return _open_episode(path)["traj"]

    def __len__(self) -> int:
        return len(self.windows)

    def source_counts(self) -> dict[str, int]:
        return {source: len(indices) for source, indices in sorted(self.by_source.items())}

    def __getitem__(self, index: int) -> dict:
        window = self.windows[index]
        ep = self.episodes[window.episode_index]
        traj = self._trajectory(ep.path)
        start = window.start
        obs = [traj.get(t, decompress=False)["obs"]
               for t in range(start, start + self.window_size)]
        front = np.ascontiguousarray(np.stack([o["camera_front_image"] for o in obs]))
        if front.shape != (8, 224, 224, 3) or front.dtype != np.uint8:
            raise ValueError(f"RGB front inatteso: {ep.path}: {front.shape} {front.dtype}")
        sample = {"front": torch.from_numpy(front), "task": window.prompt,
                  "source": ep.source, "relative_path": ep.relative_path,
                  "start": start, "task_id": ep.task_id,
                  "supervision": ep.supervision}
        if ep.source != "human":
            gripper = np.ascontiguousarray(np.stack([o["camera_gripper_image"] for o in obs]))
            if gripper.shape != (8, 224, 224, 3) or gripper.dtype != np.uint8:
                raise ValueError(f"RGB gripper inatteso: {ep.path}: {gripper.shape} {gripper.dtype}")
            sample["gripper"] = torch.from_numpy(gripper)
        if ep.supervision == "joint":
            actions = np.ascontiguousarray(np.stack([
                traj.get(t, decompress=False)["action"]
                for t in range(start, start + self.action_horizon)
            ]))
            if actions.shape != (7, 7) or actions.dtype != np.float32 or not np.isfinite(actions).all():
                raise ValueError(f"Action invalide: {ep.path}, start={start}, {actions.shape}")
            sample["action"] = torch.from_numpy(actions)
            # No video padding, no action padding: exactly 7 real labels from saved PKL.
            sample["action_is_pad"] = torch.zeros(7, dtype=torch.bool)
            if (ep.synthetic_terminal_extension and
                start == ep.num_frames - self.window_size):
                # New trailing frame N ensures the *old* synthetic action N-1
                # appears at the end of this final 7-action chunk.
                if not np.array_equal(actions[-1], np.zeros(7, dtype=np.float32)):
                    raise ValueError(f"Action di apertura finale mancante: {ep.path}")
        return sample


def load_splits(dataset_root: str | Path, *, window_size: int = 8,
                stride: int = 5, action_horizon: int = 7):
    """Costruisce train_joint, train_wm_only, val_joint (senza OOD)."""
    root = Path(dataset_root).expanduser().resolve()
    manifest = root / "metadata/manifest.jsonl"
    stats_path = root / "metadata/action_stats.json"
    prompts_path = root / "metadata/task_prompts.json"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    stats = _read_json(stats_path)
    prompts = _read_json(prompts_path)
    if stats.get("normalization") != "MIN_MAX" or stats.get("action_shape") != [7]:
        raise ValueError("Statistiche action non coerenti con ACTION=MIN_MAX, dim=7")
    if not all(len(stats.get(field, [])) == 7 for field in ("min", "max", "mean", "std")):
        raise ValueError("Statistiche action incomplete")
    seen_paths: set[str] = set()
    groups: dict[tuple[str, str], list[Episode]] = {
        ("train", "joint"): [], ("train", "wm_only"): [],
        ("validation", "joint"): [],
    }
    hasher = hashlib.sha256()
    for f in (manifest, stats_path, prompts_path, root / "metadata/splits.json"):
        if f.exists():
            hasher.update(f.name.encode() + f.read_bytes())
    for line_num, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        rel = row["relative_path"]
        if rel in seen_paths or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(f"Path duplicato o non relativo nel manifest, linea {line_num}: {rel}")
        seen_paths.add(rel)
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        split, supervision = row["split"], row["supervision"]
        task_id = row.get("task_id")
        if task_id in OOD_TASKS and split != "ood_test":
            raise ValueError(f"Contaminazione OOD: {rel} ({split})")
        if split == "ood_test":
            continue
        if (split, supervision) not in groups:
            raise ValueError(f"Split/supervisione inattesi: {split}/{supervision} in {rel}")
        if int(row.get("window_size", -1)) != window_size or int(row.get("stride", -1)) != stride:
            raise ValueError(f"Finestra/stride diversi nel manifest: {rel}")
        if bool(row["has_action_supervision"]) != (supervision == "joint"):
            raise ValueError(f"Supervisione incoerente: {rel}")
        mode = row["prompt_mode"]
        payload = _open_episode(str(path))
        prompt = None
        saved = None
        if mode == "window_prompts":
            saved = tuple((int(w["start"]), w["prompt"]) for w in payload["window_prompts"])
        elif mode in ("episode_prompt", "language_instruction"):
            prompt = payload[mode]
        elif mode == "task_mapping":
            if task_id is None or f"{task_id:02d}" not in prompts:
                raise ValueError(f"Mapping prompt mancante per {rel}, task={task_id}")
            prompt = prompts[f"{task_id:02d}"]
        else:
            raise ValueError(f"prompt_mode inatteso: {mode}")
        if len(payload["traj"]) != int(row["num_frames"]):
            raise ValueError(f"Lunghezza PKL incoerente con manifest: {rel}")
        ep = Episode(str(path), rel, row["source"], split, supervision, task_id,
                     int(row["num_frames"]), row["window_policy"], mode, prompt,
                     saved, bool(row.get("synthetic_terminal_extension", False)))
        groups[(split, supervision)].append(ep)
    joint = MixtureWindowDataset(groups[("train", "joint")],
                                 window_size=window_size, stride=stride, action_horizon=action_horizon)
    wm_only = MixtureWindowDataset(groups[("train", "wm_only")],
                                   window_size=window_size, stride=stride, action_horizon=action_horizon)
    validation = MixtureWindowDataset(groups[("validation", "joint")],
                                      window_size=window_size, stride=stride, action_horizon=action_horizon)
    return joint, wm_only, validation, stats, hasher.hexdigest()
