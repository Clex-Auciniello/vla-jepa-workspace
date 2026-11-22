#!/usr/bin/env python3
"""Statistiche media ± deviazione standard dei rollout VLA-JEPA (6 esperimenti).

Stessa metodologia di analyze_osvi_results.py:
  * statistiche per task sulle osservazioni binarie (0 / 1)
  * macro = media dei tassi per task, std tra i tassi per task (ddof=0)
  * micro = media / std di tutti i rollout nello split (ddof=0)

Usa i JSON di valutazione associati ai PKL: NON apre file pickle.
Convenzione gerarchica identica ad analizza_rollout_vla_jepa.py:
  reach  = object_reached
  pick   = object_reached AND object_picked     (PICK ASSOLUTO)
  success= object_reached AND object_picked AND object_placed
Se 1,0,1 -> pick failure; 0,1,1 -> reach failure.

Si avvia da qualunque directory:
  python3 statistiche_vla_jepa_6_esperimenti.py
  python3 statistiche_vla_jepa_6_esperimenti.py --experiments E1_onepass E2_onepass
  python3 statistiche_vla_jepa_6_esperimenti.py --root /path/pick_place --output /path/output

Output (per E1, E1_onepass, E2, E2_onepass, E3, E4):
  outputs/experiments/statistiche/<esperimento>/per_rollout.csv
  outputs/experiments/statistiche/<esperimento>/per_task.csv
  outputs/experiments/statistiche/<esperimento>/train_test_summary.csv
  outputs/experiments/statistiche/<esperimento>/warnings.csv
  outputs/experiments/statistiche/<esperimento>/report.txt
  outputs/experiments/statistiche/confronto_6_esperimenti.csv
  outputs/experiments/statistiche/confronto_6_esperimenti_riassunto.txt

Nessuna dipendenza esterna. Non modifica i rollout e i CSV precedenti.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

AI_CONTROLLER = Path('/home/asus-mivia/Desktop/Alex/UR5e-2f-85/ai_controller')
DEFAULT_ROOT = AI_CONTROLLER / 'saved_rollouts/vla_jepa_controller/pick_place'
DEFAULT_OUTPUT = '/home/asus-mivia/Desktop/Alex/Train_workspace/vla-jepa/vla_jepa_workspace/outputs/experiments/statistiche'
PREVIOUS_OUTPUT = '/home/asus-mivia/Desktop/Alex/Train_workspace/vla-jepa/vla_jepa_workspace/outputs/experiments'
EXPERIMENTS = ('E1', 'E1_onepass', 'E2', 'E2_onepass', 'E3', 'E4')
OOD_TASKS = {0, 5, 10, 15}
METRICS = ('reach', 'pick', 'total_success', 'reach_failure', 'pick_failure', 'place_failure')
DISPLAY = {
    'reach': 'Reach assoluto',
    'pick': 'Pick assoluto',
    'total_success': 'Success',
    'reach_failure': 'Reach failure',
    'pick_failure': 'Pick failure',
    'place_failure': 'Place failure',
}
ALIASES = {
    'reach': {'object_reached', 'reach', 'reached', 'reach_success', 'success_reach', 'reach_correct'},
    'pick': {'object_picked', 'pick', 'picked', 'pick_success', 'success_pick', 'grasp_success'},
    'place': {'object_placed', 'place', 'placed', 'place_success', 'success_place'},
}
TASK_PATTERN = re.compile(r'task_(\d{2})\Z', re.IGNORECASE)
TRAJ_PATTERN = re.compile(r'traj_(\d+)\.json\Z', re.IGNORECASE)


def normalize_key(s: str) -> str:
    return re.sub(r'_+', '_', re.sub(r'[^a-z0-9]+', '_', str(s).lower())).strip('_')


def binary(value: Any) -> int | None:
    if type(value) is bool:
        return int(value)
    if type(value) in (int, float) and value in (0, 1):
        return int(value)
    if isinstance(value, str):
        table = {'0': 0, '1': 1, 'true': 1, 'false': 0, 'yes': 1, 'no': 0,
                 'success': 1, 'failure': 0, 'correct': 1, 'incorrect': 0,
                 'ok': 1, 'ko': 0, 'si': 1, 'sì': 1}
        return table.get(value.strip().lower())
    return None


def leaves(obj: Any, prefix: str = ''):
    if isinstance(obj, dict):
        for k, value in obj.items():
            new_path = (prefix + '.' if prefix else '') + str(k)
            yield from leaves(value, new_path)
    elif isinstance(obj, list):
        if len(obj) <= 15:
            for i, v in enumerate(obj):
                if isinstance(v, dict):
                    yield from leaves(v, f'{prefix}.{i}')
    else:
        yield prefix, obj


def flag(data: dict, name: str) -> int:
    matches = []
    for path, raw in leaves(data):
        leaf_name = normalize_key(path.rsplit('.', 1)[-1])
        if leaf_name in ALIASES[name]:
            value = binary(raw)
            if value is None:
                raise ValueError(f'{name}: valore non binario in {path} ({raw!r})')
            matches.append((path, value))
    if not matches:
        raise ValueError(f"{name}: campo non trovato. Attesi {', '.join(sorted(ALIASES[name]))}; "
                         f'chiavi disponibili {list(data)[:20]}')
    if len({value for _, value in matches}) > 1:
        raise ValueError(f'{name}: flag contraddittori {matches}')
    return matches[0][1]


def stats(values: list[float]) -> dict:
    """Deviazione standard di popolazione, come nello script OSVI: ddof=0."""
    if not values:
        return {'n': 0, 'sum': '', 'mean': '', 'std': ''}
    mean = sum(values) / len(values)
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / len(values))
    return {'n': len(values), 'sum': sum(values), 'mean': mean, 'std': std}


def percent(x):
    return '' if x == '' else 100 * x


def show(x, digits=2):
    return 'N/A' if x == '' else f'{x:.{digits}f}'


def write_csv(file: Path, rows: list[dict], cols: list[str]):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def read_previous_csv(experiment: str, path: Path, warnings: list[dict]) -> dict:
    """Se presente, permette di confrontare gli esiti con il precedente analyzer."""
    if not path.exists():
        return {}
    previous = {}
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        for r in csv.DictReader(stream):
            try:
                key = (int(r['task']), int(r['traiettoria']))
                previous[key] = (int(r['reach']), int(r['pick']), int(r['place']))
            except (KeyError, ValueError):
                warnings.append({'esperimento': experiment, 'file': str(path),
                                 'problema': 'Riga del vecchio 01_rollout_dettaglio.csv non valida'})
    return previous


def analyze(experiment: str, root: Path, output: Path, previous_dir: Path, expected: int):
    warnings: list[dict] = []
    valid: list[dict] = []
    normalizations = 0
    seen = set()
    previous = read_previous_csv(experiment,
                                 previous_dir / experiment / '01_rollout_dettaglio.csv', warnings)
    current_keys = set()

    # I JSON validi sono soltanto quelli direttamente in task_XX.
    for task in range(16):
        task_dir = root / f'task_{task:02d}'
        if not task_dir.is_dir():
            warnings.append({'esperimento': experiment, 'file': str(task_dir),
                             'problema': 'Cartella task mancante'})
            continue
        for p in sorted(task_dir.glob('*.json')):
            m = TRAJ_PATTERN.fullmatch(p.name)
            if m is None:
                continue  # non confondere configurazioni/metadati con rollout
            traj = int(m.group(1))
            key = (task, traj)
            if key in seen:
                warnings.append({'esperimento': experiment, 'file': str(p),
                                 'problema': f'ID duplicato task={task:02d}, traj={traj}; escluso'})
                continue
            seen.add(key)
            try:
                with p.open('r', encoding='utf-8-sig') as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError('JSON non oggetto')
                raw_reach, raw_pick, raw_place = (flag(data, f) for f in ('reach', 'pick', 'place'))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                warnings.append({'esperimento': experiment, 'file': str(p),
                                 'problema': 'Metriche non leggibili: ' + str(exc)})
                continue

            reach = raw_reach
            pick = int(bool(raw_reach and raw_pick))
            success = int(bool(raw_reach and raw_pick and raw_place))
            if (raw_reach, raw_pick, raw_place) != (reach, pick, success):
                normalizations += 1
            if (task, traj) in previous:
                if previous[task, traj] != (reach, pick, success):
                    warnings.append({'esperimento': experiment, 'file': str(p),
                                     'problema': 'DISCORDANZA con analyzer precedente: ' +
                                     f'precedente={previous[task,traj]} nuovo={(reach,pick,success)}'})
            elif previous:
                warnings.append({'esperimento': experiment, 'file': str(p),
                                 'problema': 'Rollout assente nel CSV precedente'})
            current_keys.add((task, traj))
            pkl_path = p.with_suffix('.pkl')
            if not pkl_path.is_file():
                warnings.append({'esperimento': experiment, 'file': str(pkl_path),
                                 'problema': 'PKL associato non presente (JSON comunque incluso)'})

            record = {
                'esperimento': experiment,
                'gruppo': 'OTD' if task in OOD_TASKS else 'TD',
                'task': f'task_{task:02d}', 'traiettoria': f'traj_{traj:03d}',
                'reach': reach, 'pick': pick, 'total_success': success,
                'reach_failure': 1 - reach,
                'pick_failure': int(reach == 1 and pick == 0),
                'place_failure': int(pick == 1 and success == 0),
                'reach_originale': raw_reach,
                'pick_originale': raw_pick,
                'place_originale': raw_place,
                'json': str(p.relative_to(root)),
                'pkl': str(pkl_path.relative_to(root)) if pkl_path.is_file() else '',
            }
            valid.append(record)
        for pkl in sorted(task_dir.glob('traj_*.pkl')):
            try:
                tnum = int(pkl.stem.split('_', 1)[1])
            except (IndexError, ValueError):
                continue
            if (task, tnum) not in current_keys:
                warnings.append({'esperimento': experiment, 'file': str(pkl),
                                 'problema': 'PKL senza JSON valido associato'})

    if previous:
        for (task, traj) in sorted(set(previous) - current_keys):
            warnings.append({'esperimento': experiment, 'file': f'task_{task:02d}/traj_{traj:03d}.json',
                             'problema': 'Presente nel CSV precedente, assente tra JSON validi'})

    if not valid:
        raise RuntimeError(f'nessun JSON valutabile in {root}')

    # Esattamente il numero atteso per task: default 4 (anche se possono iniziare da traj_001).
    counts = Counter(int(r['task'].split('_')[1]) for r in valid)
    for task in range(16):
        if counts[task] != expected:
            warnings.append({'esperimento': experiment, 'file': f'task_{task:02d}',
                             'problema': f'Numero JSON validi: {counts[task]}, attesi: {expected}'})

    per_task = []
    for task in range(16):
        subset = [r for r in valid if r['task'] == f'task_{task:02d}']
        row = {'esperimento': experiment, 'gruppo': 'OTD' if task in OOD_TASKS else 'TD',
               'task': f'task_{task:02d}', 'n_rollout': len(subset)}
        for metric in METRICS:
            s = stats([r[metric] for r in subset])
            for k, v in s.items():
                row[f'{metric}_{k}'] = v
            row[f'{metric}_mean_pct'] = percent(s['mean'])
            row[f'{metric}_std_pct'] = percent(s['std'])
        per_task.append(row)

    per_split = []
    for split in ('TD', 'OTD', 'ALL'):
        selected_tasks = [r for r in per_task if split == 'ALL' or r['gruppo'] == split]
        selected_records = [r for r in valid if split == 'ALL' or r['gruppo'] == split]
        for metric in METRICS:
            # Script OSVI: std macro = std delle medie per task (NON media delle std intra-task).
            task_means = [r[f'{metric}_mean'] for r in selected_tasks if r[f'{metric}_mean'] != '']
            macro = stats(task_means)
            micro = stats([r[metric] for r in selected_records])
            per_split.append({
                'esperimento': experiment, 'gruppo': split, 'metrica': metric,
                'n_task': macro['n'], 'n_rollout': micro['n'], 'successi': micro['sum'],
                'macro_mean': macro['mean'], 'macro_std_between_tasks': macro['std'],
                'micro_mean': micro['mean'], 'micro_std_trajectories': micro['std'],
                'macro_mean_pct': percent(macro['mean']),
                'macro_std_between_tasks_pct': percent(macro['std']),
                'micro_mean_pct': percent(micro['mean']),
                'micro_std_trajectories_pct': percent(micro['std']),
            })

    output.mkdir(parents=True, exist_ok=True)
    roll_cols = ['esperimento', 'gruppo', 'task', 'traiettoria', *METRICS,
                 'reach_originale', 'pick_originale', 'place_originale', 'json', 'pkl']
    task_cols = ['esperimento', 'gruppo', 'task', 'n_rollout']
    for metric in METRICS:
        task_cols += [f'{metric}_{v}' for v in ('n', 'sum', 'mean', 'std', 'mean_pct', 'std_pct')]
    split_cols = ['esperimento', 'gruppo', 'metrica', 'n_task', 'n_rollout', 'successi',
                  'macro_mean', 'macro_std_between_tasks', 'micro_mean',
                  'micro_std_trajectories', 'macro_mean_pct', 'macro_std_between_tasks_pct',
                  'micro_mean_pct', 'micro_std_trajectories_pct']
    write_csv(output / 'per_rollout.csv', valid, roll_cols)
    write_csv(output / 'per_task.csv', per_task, task_cols)
    write_csv(output / 'train_test_summary.csv', per_split, split_cols)
    write_csv(output / 'warnings.csv', warnings, ['esperimento', 'file', 'problema'])

    report = [f'VLA-JEPA — {experiment} — media e deviazione standard',
              f'Input: {root}', f'Rollout validi: {len(valid)} / {16 * expected}',
              f'Normalizzazioni gerarchiche: {normalizations}',
              f'Warning: {len(warnings)} (vedi warnings.csv)',
              'std di popolazione (ddof=0)',
              'macro = media delle medie dei task; std tra le medie dei task',
              'micro = media e std di tutti i singoli rollout',
              'Pick assoluto = reach AND pick; Success = reach AND pick AND place',
              'Valori espressi in percentuale sotto (std in punti percentuali).', '']
    for split in ('TD', 'OTD', 'ALL'):
        report.append(f'==== {split} ====')
        for r in per_split:
            if r['gruppo'] == split and r['metrica'] in ('reach', 'pick', 'total_success'):
                report.append(
                    f"{DISPLAY[r['metrica']]}: {r['successi']}/{r['n_rollout']} | "
                    f"macro={show(r['macro_mean_pct'])} ± {show(r['macro_std_between_tasks_pct'])} pp | "
                    f"micro={show(r['micro_mean_pct'])} ± {show(r['micro_std_trajectories_pct'])} pp"
                )
        report.append('')
    report.append('Controlla warnings.csv prima di riportare i dati nelle slide.')
    (output / 'report.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(f'  {experiment}: {len(valid)} rollout; warning={len(warnings)}; normalizzazioni={normalizations}')
    return per_split, len(valid), len(warnings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT,
                        help='Cartella con E1/E1_onepass/E2/E2_onepass/E3/E4')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='Cartella statistiche, indipendente dai CSV precedenti')
    parser.add_argument('--experiments', nargs='+', choices=EXPERIMENTS,
                        default=list(EXPERIMENTS), help='Subset di esperimenti da analizzare')
    parser.add_argument('--expected-rollouts-per-task', type=int, default=4,
                        help='Controllo presenza task; non impone un intervallo di indici traj')
    parser.add_argument('--previous-output', type=Path, default=PREVIOUS_OUTPUT,
                        help='Cartella CSV precedente da confrontare, se esiste')
    args = parser.parse_args()
    if args.expected_rollouts_per_task < 1:
        parser.error('--expected-rollouts-per-task deve essere >= 1')
    root, out = args.root.expanduser(), args.output.expanduser()
    if not root.is_dir():
        parser.error(f'Percorso inesistente: {root}')
    out.mkdir(parents=True, exist_ok=True)

    all_stats = []
    failures = []
    for experiment in dict.fromkeys(args.experiments):
        try:
            report, _, _ = analyze(experiment, root / experiment, out / experiment,
                                   args.previous_output.expanduser(), args.expected_rollouts_per_task)
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append((experiment, str(exc)))
            print(f'[ERRORE] {experiment}: {exc}', file=sys.stderr)
        else:
            all_stats.extend(report)

    # Versione compatta già pronta per il confronto della slide.
    comparison = []
    for experiment in dict.fromkeys(args.experiments):
        for group in ('TD', 'OTD', 'ALL'):
            rows = {r['metrica']: r for r in all_stats
                    if r['esperimento'] == experiment and r['gruppo'] == group}
            if len(rows) != len(METRICS):
                continue
            entry = {'esperimento': experiment, 'gruppo': group,
                     'n_rollout': rows['total_success']['n_rollout'],
                     'n_task': rows['total_success']['n_task']}
            for metric in ('reach', 'pick', 'total_success'):
                for name in ('successi', 'macro_mean_pct', 'macro_std_between_tasks_pct',
                             'micro_mean_pct', 'micro_std_trajectories_pct'):
                    entry[f'{metric}_{name}'] = rows[metric][name]
            comparison.append(entry)

    cols = ['esperimento', 'gruppo', 'n_rollout', 'n_task']
    for metric in ('reach', 'pick', 'total_success'):
        for field in ('successi', 'macro_mean_pct', 'macro_std_between_tasks_pct',
                      'micro_mean_pct', 'micro_std_trajectories_pct'):
            cols.append(f'{metric}_{field}')
    write_csv(out / 'confronto_6_esperimenti.csv', comparison, cols)

    text = ['VLA-JEPA — Confronto 6 esperimenti — media ± std tra task (MACRO)',
            'Nota: media ± std in percentuale; std in punti percentuali; ddof=0.',
            'Gruppi: TD=12 task (48 rollout), OTD=4 task (16 rollout), ALL=16 task (64 rollout).',
            'Se manca un rollout, i denominatori effettivi sono riportati in CSV.', '']
    for r in comparison:
        text.append(f"{r['esperimento']:11s} {r['gruppo']:3s} | "
                    f"Reach {show(r['reach_macro_mean_pct']):>6s} ± {show(r['reach_macro_std_between_tasks_pct']):>6s}% | "
                    f"Pick {show(r['pick_macro_mean_pct']):>6s} ± {show(r['pick_macro_std_between_tasks_pct']):>6s}% | "
                    f"Success {show(r['total_success_macro_mean_pct']):>6s} ± {show(r['total_success_macro_std_between_tasks_pct']):>6s}%")
    if failures:
        text.extend(['', 'ERRORI:', *[f'{name}: {err}' for name, err in failures]])
    (out / 'confronto_6_esperimenti_riassunto.txt').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(f'\nRisultati: {out}')
    print('\n'.join(text))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
