#!/usr/bin/env python3
"""Audit read-only degli start/prompt Exploration nelle due sorgenti Mixture."""
from __future__ import annotations

import importlib
import json
import pickle
import re
from collections import Counter
from pathlib import Path

WINDOW = 8
STRIDE = 5
ROOT = Path('/mnt/beegfs/a.cuciniello9/datasets/mixture')
OUT = Path.cwd() / 'audit_exploration_window_prompts.json'

importlib.import_module('savers')
importlib.import_module('multi_task_il.datasets.savers')


def motion_label(step):
    for container in (step, step.get('info'), step.get('obs')):
        if isinstance(container, dict) and container.get('motion_label') is not None:
            return container['motion_label']
    return None


rows = []
counts = Counter()
examples = {'missing_final': [], 'missing_regular': []}

for source, directory in (
    ('exploration_action', ROOT / 'exploration_action_preprocessed'),
    ('exploration_wm_only', ROOT / 'robotic_wm_only'),
):
    paths = [p for p in directory.glob('E*.pkl') if re.fullmatch(r'E\d+', p.stem)]
    paths.sort()
    print(f'\n[{source}] File Exploration: {len(paths)}')
    for file in paths:
        try:
            with file.open('rb') as stream:
                data = pickle.load(stream)
            traj = data['traj']
            n = len(traj)
            if n < WINDOW:
                raise ValueError(f'Meno di {WINDOW} frame')
            entries = data['window_prompts']
            if not isinstance(entries, list):
                raise ValueError('window_prompts non è una lista')
            if any(not isinstance(v, dict) or not isinstance(v.get('start'), int)
                   or not isinstance(v.get('prompt'), str) or not v['prompt'].strip()
                   for v in entries):
                raise ValueError('window_prompts malformato')
            actual = [v['start'] for v in entries]
            if len(actual) != len(set(actual)):
                raise ValueError('Start duplicati')
            regular = list(range(0, n - WINDOW + 1, STRIDE))
            final_start = n - WINDOW
            desired = sorted(set(regular + [final_start]))
            missing_regular = sorted(set(regular) - set(actual))
            missing_final = final_start not in actual
            extra = sorted(set(actual) - set(desired))
            align = data.get('preprocessing', {}).get('align_last_window')
            legacy = regular.copy()
            if align is True and legacy[-1] != final_start:
                legacy[-1] = final_start
            legacy_matches = actual == legacy if isinstance(align, bool) else None

            row = {
                'file': str(file), 'source': source, 'frames': n,
                'align_last_window': align, 'saved_starts': actual,
                'final_start': final_start, 'missing_final': missing_final,
                'missing_regular': missing_regular, 'extra_starts': extra,
                'legacy_matches': legacy_matches,
                'missing_starts_for_new_loader': sorted(set(desired) - set(actual)),
            }
            rows.append(row)
            counts[(source, 'episodes')] += 1
            counts[(source, 'already_final')] += not missing_final
            counts[(source, 'missing_final')] += missing_final
            counts[(source, 'missing_regular')] += bool(missing_regular)
            counts[(source, 'missing_total_prompts')] += len(row['missing_starts_for_new_loader'])
            counts[(source, 'legacy_mismatch')] += legacy_matches is False
            counts[(source, 'extra_starts')] += bool(extra)

            for issue, starts in (
                ('missing_final', [final_start] if missing_final else []),
                ('missing_regular', missing_regular),
            ):
                if starts and len(examples[issue]) < 3:
                    start = starts[0]
                    labels = [motion_label(traj.get(t, decompress=False))
                              for t in range(start, start + WINDOW)]
                    examples[issue].append({
                        'file': str(file), 'frames': n, 'start': start,
                        'align_last_window': align,
                        'nearby_saved_prompts': entries[-3:],
                        'labels_for_missing_window': [repr(x) for x in labels],
                        'first_step_keys': list(traj.get(start, decompress=False).keys()),
                        'first_info_keys': list((traj.get(start, decompress=False).get('info') or {}).keys())
                        if isinstance(traj.get(start, decompress=False).get('info'), dict) else [],
                    })
        except Exception as exc:
            counts[(source, 'errors')] += 1
            rows.append({'file': str(file), 'source': source, 'error': str(exc)})
            print('  ERRORE:', file.name, exc)

    for field in ('episodes', 'already_final', 'missing_final', 'missing_regular',
                  'missing_total_prompts', 'legacy_mismatch', 'extra_starts', 'errors'):
        print(f'  {field}: {counts[(source, field)]}')

print('\nESEMPI PER RICOSTRUZIONE PROMPT')
for issue, entries in examples.items():
    print(f'\n{issue}:')
    for ex in entries:
        print(json.dumps(ex, ensure_ascii=False, indent=2))

report = {
    'settings': {'window_size': WINDOW, 'stride': STRIDE},
    'summary': {f'{src}.{key}': count for (src, key), count in counts.items()},
    'episodes': rows,
    'examples': examples,
}
OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'\nReport completo: {OUT}')
