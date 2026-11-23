#!/usr/bin/env python3
"""Build mixture_training from the existing Mixture without altering the sources.

Only COD/OSVI/VLA-JEPA rollout PKLs are rewritten: exactly one synthetic terminal
step is appended with an unchanged copy of the last observation and a float32
7-D zero action. Other PKLs are copied byte-for-byte.

Training window policies are recorded in metadata/manifest.jsonl, NOT materialized:
  * exploration: saved_starts (use the original window_prompts exactly)
  * merged, rollout, Plays: stride_plus_final (append final window start)
  * human: stride_only (preserve the previous preprocessing convention)

Output layout:
  robot_joint/task_XX/{merged,cod,osvi,vla_jepa}__*.pkl
  robot_joint/exploration/E*.pkl
  robot_joint/plays/P*.pkl
  wm_only/human/task_XX/*.pkl
  wm_only/robotic/{exploration,plays}/*.pkl
  metadata/{manifest.jsonl,splits.json,action_stats.json,...}

No Qwen/V-JEPA image transformations or MIN_MAX normalization are performed here.
Action statistics are computed from TRAIN episodes only; normalization belongs
in the eventual dataloader / LeRobot preprocessor.

Execution requires the same PYTHONPATH as the existing loaders for unpickling
savers.Trajectory; only load PKLs from a trusted dataset.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import pickle
import random
import re
import shutil
import sys
import tempfile
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ROOT = Path('/mnt/beegfs/a.cuciniello9/datasets/mixture')
WINDOW = 8
STRIDE = 5
CHUNK = 7
OOD_TASKS = {0, 5, 10, 15}
TRAIN_TASKS = tuple(t for t in range(16) if t not in OOD_TASKS)
ROLL_OUT_SOURCES = frozenset(('cod', 'osvi', 'vla_jepa'))
IMAGE_KEYS = ('camera_front_image', 'camera_gripper_image')


@dataclass(frozen=True)
class Item:
    source: Path
    relative_destination: Path
    group: str
    supervision: str
    task_id: int | None
    window_policy: str
    prompt_mode: str
    extend_terminal: bool

    @property
    def split(self) -> str:
        return 'ood_test' if self.task_id in OOD_TASKS else 'train'


def _json_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix='.' + path.name + '_', suffix='.tmp',
                                     delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write('\n')
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def _jsonl_write(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix='.' + path.name + '_', suffix='.tmp',
                                     delete=False) as stream:
        tmp = Path(stream.name)
        try:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def _atomic_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix='.' + target.stem + '_', suffix='.tmp', dir=target.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copy2(source, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_pickle(data: dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('wb', dir=target.parent, prefix='.' + target.stem + '_',
                                     suffix='.tmp', delete=False) as stream:
        tmp = Path(stream.name)
        try:
            pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, target)


def _import_pickle_modules() -> None:
    # Matches vla_jepa_offline.dataset._prepare_pickle_modules().
    importlib.import_module('savers')
    importlib.import_module('multi_task_il.datasets.savers')


def _read_pkl(path: Path) -> dict:
    with path.open('rb') as stream:
        data = pickle.load(stream)
    if not isinstance(data, dict) or 'traj' not in data:
        raise ValueError(f'PKL senza dict/traj: {path}')
    return data


def _check_image(image: Any, *, path: Path, key: str) -> None:
    if not isinstance(image, np.ndarray) or image.shape != (224, 224, 3) or image.dtype != np.uint8:
        raise ValueError(f'{path}: {key}: atteso numpy uint8 RGB HWC (224,224,3); '
                         f'ottenuto {getattr(image, "shape", None)} / {getattr(image, "dtype", None)}')


def _check_data(data: dict, item: Item) -> int:
    traj = data['traj']
    n = len(traj)
    if n < WINDOW:
        raise ValueError(f'{item.source}: solo {n} frame (< {WINDOW})')
    for t in (0, n - 1):
        step = traj.get(t, decompress=False)
        if not isinstance(step, dict) or 'obs' not in step:
            raise ValueError(f'{item.source}: step {t} non valido')
        obs = step['obs']
        _check_image(obs['camera_front_image'], path=item.source, key='camera_front_image')
        if item.group != 'human':
            _check_image(obs['camera_gripper_image'], path=item.source, key='camera_gripper_image')
    if item.task_id is not None and data.get('task_id') is not None:
        if int(data['task_id']) != item.task_id:
            raise ValueError(f'{item.source}: task_id root={data["task_id"]} != directory={item.task_id}')
    if item.prompt_mode == 'window_prompts':
        windows = data.get('window_prompts')
        if not isinstance(windows, list) or not windows:
            raise ValueError(f'{item.source}: window_prompts assenti')
        seen: set[int] = set()
        for entry in windows:
            if not isinstance(entry, dict) or type(entry.get('start')) is not int:
                raise ValueError(f'{item.source}: start di finestra Exploration non valido')
            start = entry['start']
            if start in seen or not 0 <= start <= n - WINDOW:
                raise ValueError(f'{item.source}: start duplicato/fuori range: {start}')
            if not isinstance(entry.get('prompt'), str) or not entry['prompt'].strip():
                raise ValueError(f'{item.source}: prompt mancante a start={start}')
            seen.add(start)
    elif item.prompt_mode == 'episode_prompt':
        if not isinstance(data.get('episode_prompt'), str) or not data['episode_prompt'].strip():
            raise ValueError(f'{item.source}: episode_prompt assente')
    elif item.prompt_mode == 'language_instruction':
        if not isinstance(data.get('language_instruction'), str) or not data['language_instruction'].strip():
            raise ValueError(f'{item.source}: language_instruction assente')
    elif item.prompt_mode == 'task_mapping':
        if item.task_id is None:
            raise ValueError(f'{item.source}: task_mapping senza task_id')

    if item.supervision == 'joint':
        # A valid 7D target MUST be present, including the synthetic final action.
        for t in range(n):
            step = traj.get(t, decompress=False)
            action = step['action']
            if not isinstance(action, np.ndarray) or action.shape != (7,) or action.dtype != np.float32:
                raise ValueError(f'{item.source}: action[{t}] non è np.float32[7]: '
                                 f'{getattr(action, "shape", None)}, {getattr(action, "dtype", None)}')
            if not np.isfinite(action).all():
                raise ValueError(f'{item.source}: action[{t}] contiene NaN/Inf')
        if not np.array_equal(traj.get(n - 1, decompress=False)['action'],
                              np.zeros((7,), dtype=np.float32)):
            raise ValueError(f'{item.source}: ultima action non è zero[7]')
    return n


def extend_rollout(data: dict, *, source_label: str) -> dict:
    """Append exactly one terminal step to a COD/OSVI/VLA-JEPA rollout.

    Native savers.Trajectory stores tuples (obs, reward, done, info, action).
    State/image at the appended timestep is COPY, not an observed release.
    The preceding synthetic action is kept, and appended action is zero[7].
    """
    if data.get('training_preparation', {}).get('synthetic_terminal_extension'):
        raise ValueError('La sorgente sembra già estesa: rifiuto una seconda duplicazione')
    traj = data['traj']
    if not hasattr(traj, '_data') or not isinstance(traj._data, list):
        raise TypeError('Formato Trajectory._data inatteso: attesa lista di tuple')
    n = len(traj)
    if len(traj._data) != n or n < WINDOW:
        raise ValueError('Dimensioni Trajectory._data incoerenti')
    last = traj._data[-1]
    if not isinstance(last, tuple) or len(last) != 5:
        raise TypeError('Ultimo record Trajectory non è (obs,reward,done,info,action)')
    old_obs, old_reward, old_done, old_info, old_action = last
    if not isinstance(old_action, np.ndarray) or old_action.dtype != np.float32 or old_action.shape != (7,):
        raise ValueError('Ultima action non è float32[7]')
    if not np.array_equal(old_action, np.zeros(7, dtype=np.float32)):
        raise ValueError('Ultima action del rollout non è già [0]*7')

    # Keep original observations and actions. Move the single episode-end flag
    # from the original last record to the appended one (without fabricating movement).
    if old_info is not None and not isinstance(old_info, dict):
        raise TypeError('Ultimo info di rollout non è dict o None')
    prior_info = copy.deepcopy(old_info)
    added_info = copy.deepcopy(old_info) if old_info is not None else {}
    for key in ('is_last', 'is_terminal'):
        if prior_info is not None and key in prior_info:
            prior_info[key] = False
            added_info[key] = True
    if 'index' in added_info and isinstance(added_info['index'], (int, np.integer)):
        added_info['index'] = int(added_info['index']) + 1
    # Commanded target in the old record, if present, does not describe the synthetic step.
    added_info.pop('commanded_action', None)
    added_info['synthetic_terminal_extension'] = True
    added_info['synthetic_observation'] = True
    added_info['synthetic_action_target'] = 'open_gripper_without_EEF_motion'

    # NOTE: savers.Trajectory._raw_state is NOT necessarily one-to-one with
    # _data. Real rollout sources can have n+1 raw states for n trajectory
    # steps (the extra state is the endpoint of the last transition). Do not
    # reject these valid, pre-existing files. Preserve their original offset:
    # appending one trajectory step also appends one terminal raw state.
    raw = getattr(traj, '_raw_state', None)
    if raw is not None:
        if not isinstance(raw, list):
            raise TypeError('Trajectory._raw_state non è lista/None')
        raw_original_len = len(raw)
        if raw_original_len not in (0, n, n + 1):
            raise ValueError(
                f'len(_raw_state)={raw_original_len}, len(traj) originale={n}; '
                'atteso 0, n oppure n+1 (verificare formato sorgente)'
            )

    traj._data[-1] = (old_obs, old_reward, False, prior_info, old_action)
    new_step = (copy.deepcopy(old_obs), None, True, added_info, np.zeros(7, dtype=np.float32))
    traj._data.append(new_step)
    if raw is not None and raw_original_len > 0:
        # Keep raw_state - data length difference unchanged (0 or +1).
        raw.append(copy.deepcopy(raw[-1]))
        if len(raw) - len(traj._data) != raw_original_len - n:
            raise RuntimeError('Offset _raw_state/_data modificato dalla duplicazione terminale')
    if len(traj) != n + 1:
        raise RuntimeError('Il Trajectory non ha acquistato esattamente un frame')
    new_action = traj.get(n, decompress=False)['action']
    if new_action.shape != (7,) or new_action.dtype != np.float32 or not np.array_equal(new_action, np.zeros(7, np.float32)):
        raise RuntimeError('Il frame duplicato non contiene action float32 zero[7]')
    for key in IMAGE_KEYS:
        before = traj.get(n - 1, decompress=False)['obs'][key]
        after = traj.get(n, decompress=False)['obs'][key]
        if not np.array_equal(before, after):
            raise RuntimeError(f'Immagine {key} finale non duplicata identicamente')
    for key in ('EEF_state', 'gripper_state', 'action_world'):
        before_obs = traj.get(n - 1, decompress=False)['obs']
        after_obs = traj.get(n, decompress=False)['obs']
        if key in before_obs and not np.array_equal(before_obs[key], after_obs[key]):
            raise RuntimeError(f'Campo {key} modificato nel frame duplicato')

    data['training_preparation'] = {
        'synthetic_terminal_extension': True,
        'original_num_frames': n,
        'added_frame_index': n,
        'synthetic_terminal_action': [0.0] * 7,
        'observation_is_copy_of_original_final_frame': True,
        'release_was_not_observed': True,
        'terminal_done_moved_to_appended_step': True,
        'source_group': source_label,
    }
    return data


def _candidate_pkls(folder: Path, glob_pat: str) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f'Directory sorgente mancante: {folder}')
    paths = sorted(p for p in folder.glob(glob_pat) if p.is_file())
    if not paths:
        raise FileNotFoundError(f'Nessun PKL in {folder} con pattern {glob_pat}')
    return paths


def gather(root: Path) -> list[Item]:
    items: list[Item] = []
    def add(files: list[Path], dest_parent: Path, *, prefix: str,
            group: str, supervision: str, task_id: int | None,
            window_policy: str, prompt_mode: str, extend: bool = False) -> None:
        for file in files:
            if file.suffix.lower() != '.pkl':
                raise ValueError(f'File non-PKL inatteso: {file}')
            new_name = (f'{prefix}__' if prefix else '') + file.name
            items.append(Item(file, dest_parent / new_name, group, supervision, task_id,
                              window_policy, prompt_mode, extend))

    # Robot episodes with pick-place tasks, merged under the same task_XX directory.
    task_sources = (
        ('merged', root / 'vla_jepa_offline_merged', False, 'language_instruction'),
        ('cod', root / 'rollouts/cod_preprocessed', True, 'task_mapping'),
        ('osvi', root / 'rollouts/osvi_preprocessed', True, 'task_mapping'),
        ('vla_jepa', root / 'rollouts/vla_jepa_preprocessed', True, 'task_mapping'),
    )
    for source_name, folder, extend, prompt_mode in task_sources:
        if not folder.is_dir():
            raise FileNotFoundError(f'Directory sorgente mancante: {folder}')
        task_dirs = sorted(p for p in folder.iterdir() if p.is_dir() and re.fullmatch(r'task_\d{2}', p.name))
        if not task_dirs:
            raise FileNotFoundError(f'Nessuna directory task_XX in {folder}')
        for directory in task_dirs:
            tid = int(directory.name[-2:])
            if tid not in range(16):
                raise ValueError(f'Task fuori 00–15: {directory}')
            files = sorted(p for p in directory.glob('*.pkl') if p.is_file())
            if not files:
                raise ValueError(f'Directory task vuota: {directory}')
            add(files, Path('robot_joint') / directory.name, prefix=source_name,
                group=source_name, supervision='joint', task_id=tid,
                window_policy='stride_plus_final', prompt_mode=prompt_mode, extend=extend)

    add(_candidate_pkls(root / 'exploration_action_preprocessed', 'E*.pkl'),
        Path('robot_joint/exploration'), prefix='', group='exploration', supervision='joint',
        task_id=None, window_policy='saved_starts', prompt_mode='window_prompts')
    add(_candidate_pkls(root / 'plays_preprocessed_actions', 'P*.pkl'),
        Path('robot_joint/plays'), prefix='', group='plays', supervision='joint',
        task_id=None, window_policy='stride_plus_final', prompt_mode='episode_prompt')

    human_root = root / 'human_rgb_pick_place_preprocessed'
    if not human_root.is_dir():
        raise FileNotFoundError(f'Directory sorgente mancante: {human_root}')
    human_tasks = sorted(p for p in human_root.iterdir() if p.is_dir() and re.fullmatch(r'task_\d{2}', p.name))
    if not human_tasks:
        raise ValueError('Nessuna directory task_XX nei dati umani')
    for directory in human_tasks:
        tid = int(directory.name[-2:])
        if tid not in range(16):
            raise ValueError(f'Task umano fuori 00–15: {directory}')
        add(_candidate_pkls(directory, '*.pkl'), Path('wm_only/human') / directory.name,
            prefix='', group='human', supervision='wm_only', task_id=tid,
            window_policy='stride_only', prompt_mode='language_instruction')

    wm_root = root / 'robotic_wm_only'
    add([p for p in _candidate_pkls(wm_root, 'E*.pkl') if re.fullmatch(r'E\d+', p.stem)],
        Path('wm_only/robotic/exploration'), prefix='', group='robotic_wm_exploration',
        supervision='wm_only', task_id=None, window_policy='saved_starts', prompt_mode='window_prompts')
    add([p for p in _candidate_pkls(wm_root, 'P*.pkl') if re.fullmatch(r'P\d+', p.stem)],
        Path('wm_only/robotic/plays'), prefix='', group='robotic_wm_plays',
        supervision='wm_only', task_id=None, window_policy='stride_plus_final', prompt_mode='episode_prompt')

    source_paths = [str(i.source.resolve()) for i in items]
    targets = [str(i.relative_destination) for i in items]
    if len(set(source_paths)) != len(items):
        raise ValueError('Stesso PKL sorgente catalogato più volte')
    if len(set(targets)) != len(items):
        raise ValueError('Collisione nei nomi dei PKL destinazione')
    return sorted(items, key=lambda i: (str(i.relative_destination), str(i.source)))


def _validation_set(items: list[Item], seed: int, per_kind: int) -> set[str]:
    grouped: dict[tuple[int, str], list[str]] = defaultdict(list)
    for item in items:
        if item.group != 'merged' or item.task_id in OOD_TASKS:
            continue
        kind = 'scripted' if item.source.name.startswith('scripted_') else 'tfrecord'
        grouped[(item.task_id, kind)].append(str(item.source))
    selected: set[str] = set()
    for task in TRAIN_TASKS:
        for kind in ('tfrecord', 'scripted'):
            pool = sorted(grouped[(task, kind)])
            if len(pool) < per_kind:
                raise ValueError(f'Merged task_{task:02d}/{kind}: '
                                 f'attese >= {per_kind} traiettorie, trovate {len(pool)}')
            selected.update(random.Random(seed + task * 100 + (kind == 'scripted')).sample(pool, per_kind))
    return selected


def _window_starts(n: int, policy: str, data: dict) -> list[int]:
    if policy == 'saved_starts':
        return [int(entry['start']) for entry in data['window_prompts']]
    starts = list(range(0, n - WINDOW + 1, STRIDE))
    if policy == 'stride_plus_final' and starts and starts[-1] != n - WINDOW:
        starts.append(n - WINDOW)
    if policy not in ('stride_only', 'stride_plus_final'):
        raise ValueError(f'Policy sconosciuta: {policy}')
    return starts


def _stats_add(data: dict, minimum: np.ndarray, maximum: np.ndarray,
               summation: np.ndarray, sum_sq: np.ndarray) -> int:
    traj = data['traj']
    count = 0
    # Includes all synthetic zero terminal actions; no padded values are included.
    for t in range(len(traj)):
        a = np.asarray(traj.get(t, decompress=False)['action'], dtype=np.float64)
        minimum[:] = np.minimum(minimum, a)
        maximum[:] = np.maximum(maximum, a)
        summation[:] += a
        sum_sq[:] += a * a
        count += 1
    return count


def _copy_metadata_files(root: Path, out: Path, items: list[Item], resume: bool) -> int:
    """Copy sidecar JSON and other non-PKL files while preserving where they came from.

    PKL adjacent sidecars move beside their renamed PKL (e.g. cod__traj_000.json).
    Other files (CSV/JSON manifests, notes) go to metadata/source_files/<source>.
    """
    source_aliases = {
        'merged': root / 'vla_jepa_offline_merged',
        'cod': root / 'rollouts/cod_preprocessed',
        'osvi': root / 'rollouts/osvi_preprocessed',
        'vla_jepa': root / 'rollouts/vla_jepa_preprocessed',
        'exploration': root / 'exploration_action_preprocessed',
        'plays': root / 'plays_preprocessed_actions',
        'human': root / 'human_rgb_pick_place_preprocessed',
        'robotic_wm_only': root / 'robotic_wm_only',
    }
    parent_to_item = {str(it.source.with_suffix('')): it for it in items}
    total = 0
    for alias, folder in source_aliases.items():
        for src in sorted(folder.rglob('*')):
            if not src.is_file() or src.suffix.lower() == '.pkl':
                continue
            matched = parent_to_item.get(str(src.with_suffix('')))
            if matched is not None:
                dest = out / matched.relative_destination.with_suffix(src.suffix)
            else:
                dest = out / 'metadata' / 'source_files' / alias / src.relative_to(folder)
            if dest.exists() and resume:
                if src.stat().st_size != dest.stat().st_size:
                    raise ValueError(f'Resume: sidecar di dimensione diversa: {dest}')
            else:
                if dest.exists():
                    raise FileExistsError(f'Destinazione già presente (usa --resume): {dest}')
                _atomic_copy(src, dest)
            total += 1
    return total


def _run(root: Path, out: Path, *, execute: bool, resume: bool,
         seed: int, validation_per_kind: int, check_roundtrip: bool) -> None:
    if root.resolve() == out.resolve() or out.resolve().is_relative_to(root.resolve()):
        raise ValueError('La cartella output deve essere esterna a mixture/')
    items = gather(root)
    chosen_validation = _validation_set(items, seed, validation_per_kind)
    print('Sorgente:', root)
    print('Destinazione:', out)
    print('PKL da organizzare:', len(items))
    for key, count in sorted(Counter(i.group for i in items).items()):
        print(f'  {key:25s}: {count}')
    print('Validation merged:', len(chosen_validation), 'episodi')
    print('Rollout da estendere:', sum(i.extend_terminal for i in items))
    print('Task OOD esclusi da train/validation:', sorted(OOD_TASKS))
    if not execute:
        print('DRY-RUN: non è stato scritto alcun file. Aggiungi --execute.')
        return

    _import_pickle_modules()
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError(f'{out} non vuota. Usa --resume per riprendere/verificare.')
    out.mkdir(parents=True, exist_ok=True)
    stats_min = np.full(7, np.inf, dtype=np.float64)
    stats_max = np.full(7, -np.inf, dtype=np.float64)
    stats_sum = np.zeros(7, dtype=np.float64)
    stats_sq = np.zeros(7, dtype=np.float64)
    n_actions = 0
    merged_min = np.full(7, np.inf, dtype=np.float64)
    merged_max = np.full(7, -np.inf, dtype=np.float64)
    merged_sum = np.zeros(7, dtype=np.float64)
    merged_sq = np.zeros(7, dtype=np.float64)
    merged_n_actions = 0
    task_prompts: dict[str, Counter] = defaultdict(Counter)
    manifest: list[dict] = []
    totals = Counter()

    for index, item in enumerate(items, 1):
        dest = out / item.relative_destination
        split = ('validation' if str(item.source) in chosen_validation else item.split)
        if split == 'ood_test' and str(item.source) in chosen_validation:
            raise AssertionError('Contaminazione OOD in validation')
        # Always read source: validate the original data and compile stats reproducibly.
        data = _read_pkl(item.source)
        original_n = _check_data(data, item)
        source_last_obs = data['traj'].get(original_n - 1, decompress=False)['obs']
        if item.extend_terminal:
            data = extend_rollout(data, source_label=item.group)
        n = len(data['traj'])
        expected_n = original_n + int(item.extend_terminal)
        if n != expected_n:
            raise RuntimeError(f'{item.source}: lunghezza finale errata {n}!={expected_n}')

        if dest.exists() and resume:
            if item.extend_terminal:
                saved = _read_pkl(dest)
                if len(saved['traj']) != n or not saved.get('training_preparation', {}).get('synthetic_terminal_extension'):
                    raise ValueError(f'Resume: rollout esistente non esteso come previsto: {dest}')
                tail = saved['traj'].get(n - 1, decompress=False)
                if not np.array_equal(tail['action'], np.zeros(7, dtype=np.float32)):
                    raise ValueError(f'Resume: action sintetica errata: {dest}')
                for key in IMAGE_KEYS:
                    if not np.array_equal(tail['obs'][key], source_last_obs[key]):
                        raise ValueError(f'Resume: frame duplicato differente: {dest} {key}')
            else:
                if dest.stat().st_size != item.source.stat().st_size:
                    raise ValueError(f'Resume: PKL copiato ha dimensione diversa: {dest}')
        else:
            if dest.exists():
                raise FileExistsError(f'File destinazione già presente: {dest}')
            if item.extend_terminal:
                _atomic_pickle(data, dest)
                if check_roundtrip:
                    reloaded = _read_pkl(dest)
                    if len(reloaded['traj']) != n:
                        raise ValueError(f'Roundtrip non riuscito: {dest}')
                    last = reloaded['traj'].get(n - 1, decompress=False)
                    if last['action'].dtype != np.float32 or not np.array_equal(last['action'], np.zeros(7, np.float32)):
                        raise ValueError(f'Action finale errata dopo serializzazione: {dest}')
                    for key in IMAGE_KEYS:
                        if not np.array_equal(last['obs'][key], source_last_obs[key]):
                            raise ValueError(f'RGB modificati dopo serializzazione: {dest} {key}')
            else:
                _atomic_copy(item.source, dest)

        if item.group == 'merged' and item.task_id is not None:
            task_prompts[f'{item.task_id:02d}'][data['language_instruction']] += 1
        if split == 'train' and item.supervision == 'joint':
            n_actions += _stats_add(data, stats_min, stats_max, stats_sum, stats_sq)
            if item.group == 'merged':
                merged_n_actions += _stats_add(data, merged_min, merged_max, merged_sum, merged_sq)

        starts = _window_starts(n, item.window_policy, data)
        if not starts or len(starts) != len(set(starts)) or any(s < 0 or s + WINDOW > n for s in starts):
            raise ValueError(f'{item.source}: start finestre incoerenti: {starts}')
        if item.extend_terminal and (original_n - 1) not in range(starts[-1], starts[-1] + CHUNK):
            raise RuntimeError(f"{item.source}: il chunk finale non include l'action terminale originale")
        record = {
            'relative_path': item.relative_destination.as_posix(),
            'source_path': str(item.source.resolve()),
            'source': item.group,
            'source_file': str(data.get('source_file', item.source)),
            'episode_id': str(data.get('episode_id', item.source.stem)),
            'task_id': item.task_id,
            'split': split,
            'supervision': item.supervision,
            'has_action_supervision': item.supervision == 'joint',
            'num_frames': n,
            'original_num_frames': original_n,
            'num_windows': len(starts),
            'window_size': WINDOW,
            'stride': STRIDE,
            'window_policy': item.window_policy,
            'prompt_mode': item.prompt_mode,
            'synthetic_terminal_extension': item.extend_terminal,
        }
        manifest.append(record)
        totals[f'split/{split}'] += 1
        totals[f'supervision/{item.supervision}'] += 1
        totals[f'windows/{split}/{item.supervision}'] += len(starts)
        totals[f'files/{item.group}'] += 1
        totals['extended_rollouts'] += int(item.extend_terminal)
        if index % 25 == 0 or index == len(items):
            print(f'[{index}/{len(items)}] ultimo: {item.relative_destination} | '
                  f'finestre={len(starts)}, split={split}', flush=True)

    sidecars = _copy_metadata_files(root, out, items, resume)
    if not n_actions:
        raise ValueError('Nessuna action di training per MIN_MAX')
    canonical_prompts = {}
    prompt_variants = {}
    for tid in TRAIN_TASKS:
        variants = task_prompts.get(f'{tid:02d}', Counter())
        if not variants:
            raise ValueError(f'Merged non ha prompt per task {tid:02d}')
        most_common = sorted(variants.items(), key=lambda pair: (-pair[1], pair[0]))
        canonical_prompts[f'{tid:02d}'] = most_common[0][0]
        if len(most_common) > 1:
            prompt_variants[f'{tid:02d}'] = dict(most_common)
    # OOD has no merged prompt; model loader MUST resolve them only if explicitly evaluating OOD.
    fingerprint = hashlib.sha256()
    for record in manifest:
        if record['split'] == 'train' and record['has_action_supervision']:
            p = root / Path(record['source_path']).relative_to(root)
            fingerprint.update(f'{record["source_path"]}|{p.stat().st_size}|'
                               f'{p.stat().st_mtime_ns}|{record["num_frames"]}\n'.encode())
    statistics = {
        'min': stats_min.tolist(),
        'max': stats_max.tolist(),
        'mean': (stats_sum / n_actions).tolist(),
        'std': np.sqrt(np.maximum(0., stats_sq / n_actions - (stats_sum / n_actions) ** 2)).tolist(),
        'count': n_actions,
        'normalization': 'MIN_MAX',
        'action_shape': [7],
        'includes_synthetic_terminal_zero_actions': True,
        'fingerprint': fingerprint.hexdigest(),
    }
    if merged_n_actions == 0:
        raise ValueError('Nessuna action merged di training per le statistiche future')
    merged_stats = {
        'min': merged_min.tolist(), 'max': merged_max.tolist(),
        'mean': (merged_sum / merged_n_actions).tolist(),
        'std': np.sqrt(np.maximum(0., merged_sq / merged_n_actions - (merged_sum / merged_n_actions) ** 2)).tolist(),
        'count': merged_n_actions,
        'normalization': 'MIN_MAX', 'action_shape': [7],
        'includes_synthetic_terminal_zero_actions': True,
        'scope': 'merged_train_only',
    }
    split_manifest = {split: [r['relative_path'] for r in manifest if r['split'] == split]
                      for split in ('train', 'validation', 'ood_test')}
    split_manifest['seed'] = seed
    split_manifest['validation_per_merged_task_and_kind'] = validation_per_kind
    split_manifest['ood_tasks'] = sorted(OOD_TASKS)
    _jsonl_write(out / 'metadata/manifest.jsonl', manifest)
    _json_write(out / 'metadata/splits.json', split_manifest)
    _json_write(out / 'metadata/action_stats.json', statistics)
    _json_write(out / 'metadata/action_stats_merged_train.json', merged_stats)
    _json_write(out / 'metadata/task_prompts.json', canonical_prompts)
    _json_write(out / 'metadata/preparation_report.json', {
        'source_root': str(root), 'destination_root': str(out),
        'episodes': len(manifest), 'totals': dict(sorted(totals.items())),
        'copied_sidecar_files': sidecars,
        'action_statistics_count': n_actions,
        'merged_action_statistics_count': merged_n_actions,
        'prompt_variants_if_any': prompt_variants,
        'window_sampling': {
            'window_size': WINDOW, 'stride': STRIDE, 'action_horizon': CHUNK,
            'exploration': 'original window_prompts only; no new windows',
            'others_with_episode_prompt': 'regular starts + append final start if missing',
            'human': 'regular starts only',
        },
    })
    print('\nCOMPLETATO')
    print('PKL:', len(manifest), '| rollout estesi:', totals['extended_rollouts'],
          '| altri file copiati:', sidecars)
    print('Split:', {split: len(split_manifest[split]) for split in ('train', 'validation', 'ood_test')})
    print('Action train (compresi terminali sintetici):', n_actions)
    print('Manifest:', out / 'metadata/manifest.jsonl')
    print('Statistiche:', out / 'metadata/action_stats.json')
    if prompt_variants:
        print('ATTENZIONE: più varianti di prompt merged per task:', sorted(prompt_variants))
        print('Dettaglio in metadata/preparation_report.json')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_ROOT.parent / 'mixture_training')
    parser.add_argument('--execute', action='store_true', help='Esegue copie e generazione dei metadata; senza questa flag è dry-run')
    parser.add_argument('--resume', action='store_true', help='Riprende una costruzione interrotta verificando i file già presenti')
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--validation-per-kind', type=int, default=1,
                        help='1 scripted + 1 TFRecord per task merged in validation (default: 1)')
    parser.add_argument('--no-roundtrip', action='store_true', help='Salta la rilettura del PKL rollout appena scritto (più veloce)')
    args = parser.parse_args()
    if args.validation_per_kind < 1:
        parser.error('--validation-per-kind deve essere >= 1')
    try:
        _run(args.input_root.expanduser().resolve(), args.output_root.expanduser().resolve(),
             execute=args.execute, resume=args.resume, seed=args.seed,
             validation_per_kind=args.validation_per_kind,
             check_roundtrip=not args.no_roundtrip)
    except Exception as exc:
        print(f'\nERRORE: {exc}', file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
