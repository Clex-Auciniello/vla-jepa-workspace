#!/usr/bin/env python3
"""Analizza E1, E2, E3, E4 e genera 4 serie separate di CSV per la baseline.

Uso sulla Spark (nessuna libreria esterna):
  python3 analizza_rollout_vla_jepa.py

Input predefinito:
  /home/asus-mivia/Desktop/Alex/UR5e-2f-85/ai_controller/saved_rollouts/vla_jepa_controller/pick_place/{E1,E2,E3,E4}
Output predefinito:
  /home/asus-mivia/Desktop/Alex/UR5e-2f-85/ai_controller/outputs/experiments/{E1,E2,E3,E4}

Se occorre si possono cambiare --root, --output, --experiments.
Le metriche sono gerarchiche: reach=0 prevale sempre, pick=0 prevale su place;
per esempio 1,0,1 si conta come pick failure. I flag grezzi rimangono nel CSV
01_rollout_dettaglio.csv e i casi corretti sono elencati in 08_normalizzazioni.csv.
I PKL non vengono aperti: se presenti, sono verificati per nome.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OOD_TASKS = {0, 5, 10, 15}
BASE_AI_CONTROLLER = Path('/home/asus-mivia/Desktop/Alex/UR5e-2f-85/ai_controller')
DEFAULT_ROOT = BASE_AI_CONTROLLER / 'saved_rollouts/vla_jepa_controller/pick_place'
DEFAULT_OUTPUT = '/home/asus-mivia/Desktop/Alex/Train_workspace/vla-jepa/vla_jepa_workspace/outputs/experiments'
EXPERIMENTS = ('joint_training',)
GROUPS = ('TD', 'OTD')
STAGES = ('reach', 'pick', 'place')
STAGE_LABELS = {'reach': 'Reach', 'pick': 'Pick | Reach', 'place': 'Place | Pick'}
OUTCOMES = ('Successo', 'Reach failure', 'Pick failure', 'Place failure')

# Nomi effettivi del JSON: object_reached, object_picked, object_placed.
# Flag diagnostici come reached_wrong, picked_wrong, place_wrong_correct_bin,
# place_wrong_wrong_bin NON influenzano la classificazione.
# I flag extra dei fallimenti (es. cause di reach) non sono usati nel conteggio.
# Questi sono nomi accettati per la classificazione automatica.
ALIASES = {
    'reach': {'reach', 'reached', 'reaching', 'reach_success', 'success_reach',
              'reach_correct', 'correct_reach', 'reach_ok', 'ok_reach',
              'is_reach_correct', 'is_reach_success', 'is_reach_successful',
              'reached_correctly', 'reached_target', 'reach_result', 'reach_outcome',
              'reach_status', 'reach_achieved', 'object_reached'},
    'pick': {'pick', 'picked', 'grasp', 'grasped', 'pick_success', 'success_pick',
             'pick_correct', 'correct_pick', 'pick_ok', 'ok_pick',
             'is_pick_correct', 'is_pick_success', 'is_pick_successful',
             'grasp_success', 'grasp_correct', 'grasp_ok', 'picked_correctly',
             'picked_object', 'pick_result', 'pick_outcome', 'pick_status', 'object_picked'},
    'place': {'place', 'placed', 'placement', 'place_success', 'success_place',
              'place_correct', 'correct_place', 'place_ok', 'ok_place',
              'is_place_correct', 'is_place_success', 'is_place_successful',
              'placement_success', 'placement_correct', 'placed_correctly',
              'placed_in_correct_bin', 'place_result', 'place_outcome', 'place_status', 'object_placed'},
}
TASK_RE = re.compile(r'(?<![a-z0-9])task[_\- ]*0*(\d+)(?!\d)', re.IGNORECASE)
TRAJ_RE = re.compile(r'(?<![a-z0-9])(?:traj|trajectory|rollout|episode)[_\- ]*0*(\d+)(?!\d)', re.IGNORECASE)
STRIP_SUFFIX = re.compile(r'(?i)(?:[_\-](?:eval|evaluation|result|results|metadata|outcome|annotations?))+$')


@dataclass
class Rollout:
    task: int
    traj: str
    group: str
    bin_id: int | None
    reach: int
    pick: int
    place: int
    outcome: str
    json_path: Path
    pkl_path: Path | None
    raw_reach: int
    raw_pick: int
    raw_place: int


def normalized(s: str) -> str:
    return re.sub(r'_+', '_', re.sub(r'[^a-z0-9]+', '_', str(s).lower())).strip('_')


def binary(value: Any) -> int | None:
    if type(value) is bool:
        return int(value)
    if type(value) is int and value in (0, 1):
        return value
    if type(value) is float and value in (0.0, 1.0):
        return int(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ('1', 'true', 'yes', 'y', 'si', 'sì', 'ok', 'success', 'correct', 'positivo'):
            return 1
        if v in ('0', 'false', 'no', 'n', 'ko', 'failure', 'failed', 'incorrect', 'negativo'):
            return 0
    return None


def scalar_paths(obj: Any, prefix: tuple[str, ...] = ()):
    """Elenca le foglie di JSON annidati, ignorando lunghi array numerici."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from scalar_paths(v, prefix + (str(k),))
    elif isinstance(obj, list):
        # Supporta liste molto corte di dizionari, ma non lunghe liste di misure.
        if len(obj) <= 15:
            for i, val in enumerate(obj):
                if isinstance(val, dict):
                    yield from scalar_paths(val, prefix + (str(i),))
    else:
        yield '.'.join(prefix), obj


def get_explicit(obj: Any, dotted: str):
    value = obj
    for segment in dotted.split('.'):
        if isinstance(value, dict) and segment in value:
            value = value[segment]
        elif isinstance(value, list) and segment.isdecimal() and int(segment) < len(value):
            value = value[int(segment)]
        else:
            raise KeyError(dotted)
    return value


def extract_flag(obj: Any, stage: str, override: str | None):
    if override:
        try:
            raw = get_explicit(obj, override)
        except KeyError:
            raise ValueError(f"Chiave esplicita '{override}' non presente")
        val = binary(raw)
        if val is None:
            raise ValueError(f"Chiave '{override}' non binaria: {raw!r}")
        return val, override

    exact = []
    matches = []
    for dotted, value in scalar_paths(obj):
        flag = binary(value)
        if flag is None:
            continue
        keys = [normalized(part) for part in dotted.split('.')]
        leaf = keys[-1]
        if leaf in ALIASES[stage]:
            exact.append((dotted, flag))
        elif len(keys) >= 2 and keys[-2] in ALIASES[stage] and leaf in {
            'success', 'correct', 'ok', 'value', 'result', 'status', 'outcome', 'achieved'
        }:
            matches.append((dotted, flag))

    found = exact if exact else matches
    if not found:
        raise ValueError(f"Flag '{stage}' non trovato: usare --{stage}-key")
    vals = {v for _, v in found}
    if len(vals) > 1:
        raise ValueError(f"Flag '{stage}' contraddittori: {found}")
    # Se più alias coincidono numericamente il risultato è univoco.
    return found[0][1], '; '.join(p for p, _ in found)


def extract_task(path: Path, obj: Any) -> int:
    from_path = None
    for chunk in reversed(path.parts):
        m = TASK_RE.search(chunk)
        if m:
            from_path = int(m.group(1))
            break
    metadata = None
    if isinstance(obj, dict):
        for k in ('task_id', 'task_index', 'task_idx', 'task', 'variation_id'):
            if k in obj:
                raw = obj[k]
                if isinstance(raw, int) and not isinstance(raw, bool):
                    metadata = raw
                elif isinstance(raw, str):
                    m = TASK_RE.search(raw)
                    if m:
                        metadata = int(m.group(1))
                    elif raw.strip().isdecimal():
                        metadata = int(raw.strip())
                if metadata is not None:
                    break
    if from_path is not None and metadata is not None and from_path != metadata:
        raise ValueError(f'Task discordante: path={from_path}, JSON={metadata}')
    task = from_path if from_path is not None else metadata
    if task is None:
        raise ValueError('Task ID non trovato né nel percorso né nel JSON')
    if not (0 <= task <= 15):
        raise ValueError(f'Task ID {task} non compreso tra 0 e 15; verificare mapping')
    return task


def trajectory_id(path: Path, obj: Any) -> str:
    for chunk in (path.stem, *reversed(path.parts[:-1])):
        m = TRAJ_RE.search(chunk)
        if m:
            return f'{int(m.group(1)):03d}'
    if isinstance(obj, dict):
        for k in ('traj_id', 'trajectory_id', 'rollout_id', 'episode_id'):
            val = obj.get(k)
            if isinstance(val, int) and not isinstance(val, bool):
                return f'{val:03d}'
            if isinstance(val, str):
                m = TRAJ_RE.search(val)
                if m:
                    return f'{int(m.group(1)):03d}'
                if val.isdecimal():
                    return f'{int(val):03d}'
    return path.stem


def base_stem(filename: str) -> str:
    return normalized(STRIP_SUFFIX.sub('', Path(filename).stem))


def match_pkl(jpath: Path) -> Path | None:
    wanted = base_stem(jpath.name)
    for entry in jpath.parent.iterdir():
        if entry.is_file() and entry.suffix.lower() in ('.pkl', '.pickle'):
            if base_stem(entry.name) == wanted:
                return entry
    return None


def pct(n: int, d: int) -> str:
    return f'{100*n/d:.1f}' if d else ''


def write_csv(folder: Path, name: str, headers: list[str], rows: list[dict]):
    dest = folder / name
    with dest.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'  {dest.name}: {len(rows)} righe')


def analyze_experiment(root: Path, out: Path, args: argparse.Namespace, experiment: str) -> dict[str, Any] | None:
    """Produce i report per un singolo esperimento, senza mescolare i dati."""
    print(f'\n=== {experiment} ===')
    if not root.is_dir():
        print(f'ERRORE: cartella input inesistente: {root}', file=sys.stderr)
        return None
    out.mkdir(parents=True, exist_ok=True)

    json_paths = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() == '.json')
    if not json_paths:
        print(f'ERRORE: nessun JSON in {root}', file=sys.stderr)
        return None

    anomalies: list[dict] = []
    valid: list[Rollout] = []
    matched_pkl: set[Path] = set()
    seen_ids: dict[tuple[int, str], Path] = {}
    normalizations: list[dict] = []

    def anomaly(path: Path, issue: str, detail: str):
        anomalies.append({'file': str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
                          'tipo': issue, 'dettaglio': detail})

    for path in json_paths:
        try:
            with path.open('r', encoding='utf-8-sig') as f:
                obj = json.load(f)
        except (ValueError, OSError) as exc:
            anomaly(path, 'JSON_NON_LEGGIBILE', str(exc))
            continue
        if not isinstance(obj, dict):
            anomaly(path, 'JSON_NON_OGGETTO', 'La radice del JSON non è un dizionario')
            continue
        try:
            task = extract_task(path, obj)
        except ValueError as exc:
            # Un JSON di configurazione fuori da qualsiasi task non è un rollout.
            if 'Task ID non trovato' in str(exc):
                continue
            anomaly(path, 'TASK_NON_VALIDO', str(exc))
            continue

        try:
            reach, reach_src = extract_flag(obj, 'reach', args.reach_key)
            pick, pick_src = extract_flag(obj, 'pick', args.pick_key)
            place, place_src = extract_flag(obj, 'place', args.place_key)
        except ValueError as exc:
            anomaly(path, 'METRICHE_NON_LEGGIBILI', str(exc) +
                    f' | chiavi disponibili: {list(obj.keys())[:25]}')
            continue

        # Prima fase fallita prevale sulle valutazioni successive. Es.: (1,0,1)
        # va trattato come (1,0,0): reach corretto, pick fallito, place NON valido.
        raw_reach, raw_pick, raw_place = reach, pick, place
        reach = raw_reach
        pick = int(bool(reach and raw_pick))
        place = int(bool(reach and raw_pick and raw_place))

        outcome = {(0, 0, 0): 'Reach failure',
                   (1, 0, 0): 'Pick failure',
                   (1, 1, 0): 'Place failure',
                   (1, 1, 1): 'Successo'}[(reach, pick, place)]
        if (raw_reach, raw_pick, raw_place) != (reach, pick, place):
            normalizations.append({
                'json': str(path.relative_to(root)),
                'reach_originale': raw_reach, 'pick_originale': raw_pick,
                'place_originale': raw_place,
                'reach_effettivo': reach, 'pick_effettivo': pick, 'place_effettivo': place,
                'esito': outcome,
                'nota': 'Prima fase non superata: i flag delle fasi successive sono ignorati',
            })
        tid = trajectory_id(path, obj)
        key = (task, tid)
        if key in seen_ids:
            anomaly(path, 'ID_RIPETUTO',
                    f'Task {task:02d}, traiettoria {tid}; altro JSON: {seen_ids[key].relative_to(root)}. '\
                    'Entrambi conteggiati; separare le sessioni se non voluto.')
        else:
            seen_ids[key] = path

        pkl_path = match_pkl(path)
        if pkl_path:
            matched_pkl.add(pkl_path.resolve())
        else:
            anomaly(path, 'PKL_NON_TROVATO',
                    'Nessun .pkl con nome corrispondente accanto a questo JSON; JSON comunque conteggiato')

        valid.append(Rollout(task, tid, 'OTD' if task in OOD_TASKS else 'TD',
                             (task % 4) + 1, reach, pick, place, outcome, path, pkl_path,
                             raw_reach, raw_pick, raw_place))

    if not args.no_pkl_check:
        pkls = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ('.pkl', '.pickle'))
        for pkl in pkls:
            if pkl.resolve() not in matched_pkl:
                anomaly(pkl, 'PKL_SENZA_JSON_VALIDO',
                        'Nessun JSON valido abbinato; controllare valutazione e nome del file')

    write_csv(out, '07_anomalie.csv', ['file', 'tipo', 'dettaglio'], anomalies)
    if not valid:
        print('\nERRORE: nessun rollout valido. Controlla 07_anomalie.csv.', file=sys.stderr)
        print('Per visualizzare le chiavi reali: python3 -m json.tool percorso/traj_000.json | head -100')
        return None

    detail = []
    for r in sorted(valid, key=lambda e: (e.task, e.traj, str(e.json_path))):
        detail.append({
            'task': f'{r.task:02d}', 'traiettoria': r.traj, 'gruppo': r.group,
            'bin': r.bin_id, 'reach': r.reach, 'pick': r.pick, 'place': r.place,
            'reach_originale': r.raw_reach, 'pick_originale': r.raw_pick,
            'place_originale': r.raw_place,
            'normalizzato': 'SI' if (r.reach, r.pick, r.place) != (r.raw_reach, r.raw_pick, r.raw_place) else 'NO',
            'esito': r.outcome, 'json': str(r.json_path.relative_to(root)),
            'pkl': str(r.pkl_path.relative_to(root)) if r.pkl_path else '',
        })
    write_csv(out, '01_rollout_dettaglio.csv',
              ['task', 'traiettoria', 'gruppo', 'bin', 'reach', 'pick', 'place',
               'reach_originale', 'pick_originale', 'place_originale', 'normalizzato',
               'esito', 'json', 'pkl'], detail)
    write_csv(out, '08_normalizzazioni.csv',
              ['json', 'reach_originale', 'pick_originale', 'place_originale',
               'reach_effettivo', 'pick_effettivo', 'place_effettivo', 'esito', 'nota'],
              normalizations)

    grouped = {g: [r for r in valid if r.group == g] for g in GROUPS}
    pipeline = []
    failures = []
    bins = []
    groups = []

    for group in GROUPS:
        rows = grouped[group]
        n = len(rows)
        reach_ok = sum(r.reach for r in rows)
        pick_ok = sum(r.pick for r in rows)
        place_ok = sum(r.place for r in rows)

        for stage, positive, total in (('reach', reach_ok, n),
                                       ('pick', pick_ok, reach_ok),
                                       ('place', place_ok, pick_ok)):
            pipeline.append({'fase': STAGE_LABELS[stage], 'gruppo': group,
                             'successi': positive, 'denominatore': total,
                             'esito': f'{positive} / {total}', 'percentuale_%': pct(positive, total)})

        n_fail = n - place_ok
        counts = Counter(r.outcome for r in rows)
        for label in OUTCOMES:
            count = counts[label]
            failures.append({'esito': label, 'gruppo': group, 'N': count,
                             'percentuale_totale_%': pct(count, n),
                             'percentuale_fallimenti_%': '' if label == 'Successo' else pct(count, n_fail)})

        for b in range(1, 5):
            b_rows = [r for r in rows if r.bin_id == b]
            b_total = len(b_rows)
            b_success = sum(r.place for r in b_rows)
            b_place_fail = sum(r.outcome == 'Place failure' for r in b_rows)
            bins.append({'bin': f'Bin {b}', 'gruppo': group, 'successi': b_success,
                         'rollout': b_total, 'successi_rollout': f'{b_success} / {b_total}',
                         'success_rate_%': pct(b_success, b_total), 'place_failure': b_place_fail})

        groups.append({'gruppo': ('Generalizzazione (0, 5, 10, 15)' if group == 'OTD'
                                  else 'Addestramento'), 'codice': group,
                       'successi': place_ok, 'rollout': n,
                       'successi_rollout': f'{place_ok} / {n}', 'success_rate_%': pct(place_ok, n)})

    write_csv(out, '02_A_pipeline.csv',
              ['fase', 'gruppo', 'successi', 'denominatore', 'esito', 'percentuale_%'], pipeline)
    write_csv(out, '03_B_distribuzione_fallimenti.csv',
              ['esito', 'gruppo', 'N', 'percentuale_totale_%', 'percentuale_fallimenti_%'], failures)
    write_csv(out, '04_C_bin_destinazione.csv',
              ['bin', 'gruppo', 'successi', 'rollout', 'successi_rollout', 'success_rate_%', 'place_failure'], bins)
    write_csv(out, '05_D_task_visti_generalizzazione.csv',
              ['gruppo', 'codice', 'successi', 'rollout', 'successi_rollout', 'success_rate_%'], groups)

    tasks = []
    for task in range(16):
        rows = [r for r in valid if r.task == task]
        n = len(rows)
        num_success = sum(r.place for r in rows)
        tasks.append({'task': f'{task:02d}', 'gruppo': 'OTD' if task in OOD_TASKS else 'TD',
                      'bin': (task % 4) + 1, 'rollout': n, 'successi': num_success,
                      'success_rate_%': pct(num_success, n),
                      'reach_failure': sum(r.outcome == 'Reach failure' for r in rows),
                      'pick_failure': sum(r.outcome == 'Pick failure' for r in rows),
                      'place_failure': sum(r.outcome == 'Place failure' for r in rows)})
    write_csv(out, '06_risultati_per_task.csv',
              ['task', 'gruppo', 'bin', 'rollout', 'successi', 'success_rate_%',
               'reach_failure', 'pick_failure', 'place_failure'], tasks)

    total = len(valid)
    total_success = sum(r.place for r in valid)
    n_fail = total - total_success
    found_tasks = {r.task for r in valid}
    missing_tasks = sorted(set(range(16)) - found_tasks)
    summary = (
        f'Origine: {root}\n'
        f'JSON totali trovati: {len(json_paths)}\n'
        f'Rollout validi: {total}\n'
        f'TD: {len(grouped["TD"])} | OTD (0, 5, 10, 15): {len(grouped["OTD"])}\n'
        f'Successi: {total_success} / {total} ({pct(total_success, total)}%)\n'
        f'Fallimenti: {n_fail}\n'
        f'Anomalie: {len(anomalies)} (vedere 07_anomalie.csv)\n'
        f'Flag successivi ignorati per gerarchia: {len(normalizations)} '
        '(vedere 08_normalizzazioni.csv)\n'
        f'Task senza rollout validi: {missing_tasks if missing_tasks else "nessuno"}\n'
        'Metriche: Reach = reach/N; Pick|Reach = pick/reach; Place|Pick = place/pick.\n'
        'Percentuale totale (B) = N evento/N rollout nel gruppo.\n'
        'Percentuale fallimenti (B) = N tipo fallimento/N fallimenti nel gruppo.\n'
        'Place failure (C) = reach=1,pick=1,place=0, NON tutti i fallimenti nel bin.\n'
        'Mapping bin: task 00..03 -> bin1..4; 04..07 -> bin1..4; etc.\n'
        'Percentuali espresse come numeri 0..100 con un decimale e punto decimale.\n'
        'Le righe prive di denominatore hanno percentuale vuota.\n'
        'Eventuali JSON incompleti vengono esclusi dai conteggi.\n'
        'Combinazioni non sequenziali (es. 1,0,1) vengono ricondotte al primo fallimento.\n'
    )
    (out / '00_LEGGIMI_riepilogo.txt').write_text(summary, encoding='utf-8')
    print('\n' + summary)
    if anomalies:
        print('ATTENZIONE: verifica 07_anomalie.csv prima di usare i risultati nelle slide.')
    return {'esperimento': experiment, 'json_totali': len(json_paths),
            'rollout_validi': total, 'TD': len(grouped['TD']), 'OTD': len(grouped['OTD']),
            'successi': total_success, 'success_rate_%': pct(total_success, total),
            'reach_failure': sum(r.outcome == 'Reach failure' for r in valid),
            'pick_failure': sum(r.outcome == 'Pick failure' for r in valid),
            'place_failure': sum(r.outcome == 'Place failure' for r in valid),
            'normalizzazioni': len(normalizations), 'anomalie': len(anomalies),
            'task_mancanti': ';'.join(f'{t:02d}' for t in missing_tasks)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT,
                        help='Cartella contenente E1, E2, E3, E4')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='Cartella output principale; crea sottocartelle E1/E2/E3/E4')
    parser.add_argument('--experiments', nargs='+', choices=EXPERIMENTS, default=list(EXPERIMENTS),
                        help='Esperimenti da elaborare (default tutti e quattro)')
    parser.add_argument('--reach-key', help='Percorso JSON esplicito del flag reach')
    parser.add_argument('--pick-key', help='Percorso JSON esplicito del flag pick')
    parser.add_argument('--place-key', help='Percorso JSON esplicito del flag place')
    parser.add_argument('--no-pkl-check', action='store_true',
                        help='Disabilita segnalazione di PKL non abbinati a JSON validi')
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = []
    missing = []
    for experiment in dict.fromkeys(args.experiments):
        result = analyze_experiment(root / experiment, output / experiment, args, experiment)
        if result is None:
            missing.append(experiment)
        else:
            results.append(result)
    if results:
        write_csv(output, '00_riepilogo_E1_E4.csv',
                  ['esperimento', 'json_totali', 'rollout_validi', 'TD', 'OTD', 'successi',
                   'success_rate_%', 'reach_failure', 'pick_failure', 'place_failure',
                   'normalizzazioni', 'anomalie', 'task_mancanti'], results)
    print('\nCartella dei CSV:', output)
    if missing:
        print(f'ERRORE: nessun risultato per {", ".join(missing)}; controllare i percorsi.',
              file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
