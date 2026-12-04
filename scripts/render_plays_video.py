#!/usr/bin/env python3
"""Render di un episodio Plays fidato: front + gripper + episode_prompt.
Nessuna modifica ai PKL, nessun filtro cromatico. Python 3.9+, numpy, cv2, ffmpeg.
"""
import argparse
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('/mnt/beegfs/a.cuciniello9/datasets/robotic/plays_preprocessed')


class TrajectoryStorage:
    """Contenitore per leggere il campo _data senza importare ROS/savers."""
    pass


class TrajectoryUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'Trajectory' and module.split('.')[-1] == 'savers':
            return TrajectoryStorage
        # Compatibilita' con pickle NumPy 2.x in ambienti NumPy 1.x.
        if module.startswith('numpy._core'):
            module = module.replace('numpy._core', 'numpy.core', 1)
        return super().find_class(module, name)


def load_episode(path, prompt_override=None):
    # Caricare esclusivamente PKL di propria provenienza (pickle non e' sicuro).
    with path.open('rb') as f:
        obj = TrajectoryUnpickler(f).load()
    if not isinstance(obj, dict) or 'traj' not in obj:
        raise ValueError(f'{path}: atteso dizionario con chiave traj')
    traj = obj['traj']
    records = getattr(traj, '_data', None)
    if records is None:
        raise ValueError(f'{path}: traj._data non disponibile; schema differente')
    if len(records) == 0:
        raise ValueError(f'{path}: episodio vuoto')
    prompt = prompt_override or obj.get('episode_prompt') or obj.get('language_instruction')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f'{path}: episode_prompt mancante; specificare --prompt')
    return obj, records, prompt.strip()


def get_obs(record):
    if isinstance(record, (tuple, list)) and len(record) == 5:
        obs = record[0]
    elif isinstance(record, dict):
        obs = record.get('obs', record)
    else:
        raise ValueError('Record non compatibile con (obs, reward, done, info, action)')
    if not isinstance(obs, dict):
        raise ValueError('obs non e\' un dizionario')
    return obs


def as_bgr(obs, camera, mode):
    canonical = f'camera_{camera}_image'
    original = f'{camera}_camera_image'
    key = canonical if canonical in obs else original
    if key not in obs:
        raise KeyError(f'Camera {camera} assente: chiavi={list(obs)}')
    arr = np.asarray(obs[key])
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f'{key}: atteso HWC uint8, ricevuto {arr.shape}, {arr.dtype}')
    # I campi canonici sono RGB; quelli originali del recorder sono BGR.
    color = ('rgb' if key == canonical else 'bgr') if mode == 'auto' else mode
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if color == 'rgb' else arr.copy()


def fit(img, side):
    h, w = img.shape[:2]
    ratio = min(side / h, side / w)
    if (h, w) == (side, side):
        return img
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((side, side, 3), np.uint8)
    y, x = (side-size[1])//2, (side-size[0])//2
    canvas[y:y+size[1], x:x+size[0]] = resized
    return canvas


def caption(prompt, width, height):
    band = np.full((height, width, 3), (26, 29, 29), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = width / 896 * 0.85
    while scale >= 0.25:
        thickness = max(1, round(scale*2))
        lines, line = [], ''
        for word in prompt.split():
            trial = (line + ' ' + word).strip()
            if line and cv2.getTextSize(trial, font, scale, thickness)[0][0] > width-24:
                lines.append(line); line = word
            else:
                line = trial
        if line: lines.append(line)
        metrics = [cv2.getTextSize(l, font, scale, thickness) for l in lines]
        if all(m[0][0] <= width-24 for m in metrics):
            line_h = max(m[0][1]+m[1]+8 for m in metrics)
            if line_h * len(lines) <= height-8:
                break
        scale *= 0.9
    else:
        raise ValueError('Prompt troppo lungo per la fascia; aumentare --side')
    for i, (line, ((w,h),base)) in enumerate(zip(lines, metrics)):
        y = (height-len(lines)*line_h)//2+i*line_h+h
        cv2.putText(band, line, ((width-w)//2,y), font, scale, (240,240,240), thickness, cv2.LINE_AA)
    return band


def render(record, band, side, mode):
    obs = get_obs(record)
    front = fit(as_bgr(obs, 'front', mode), side)
    wrist = fit(as_bgr(obs, 'gripper', mode), side)
    return np.ascontiguousarray(np.vstack((np.hstack((front, wrist)), band)))


def write_video(frames, output, width, height, fps):
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('ffmpeg non trovato nel PATH')
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo',
           '-pixel_format', 'bgr24', '-video_size', f'{width}x{height}', '-framerate', str(fps),
           '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    if output.exists():
        raise FileExistsError(f'Output gia\' esistente: {output}')
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            if frame.shape != (height,width,3):
                raise ValueError(f'Frame shape imprevista: {frame.shape}')
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Codifica ffmpeg fallita')
    except BaseException:
        proc.kill(); proc.wait()
        output.unlink(missing_ok=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--list', action='store_true', help='Elenca gli ID e i file PKL')
    p.add_argument('--episode', help='ID (es. P00001), nome file o path assoluto PKL')
    p.add_argument('--output', type=Path, help='File MP4 di output (fuori dal dataset per default)')
    p.add_argument('--fps', type=float, default=10, help='Frame del dataset visualizzati al secondo; non tempo fisico')
    p.add_argument('--side', type=int, default=448, help='Lato in pixel di ciascuna vista (pari)')
    p.add_argument('--color-order', choices=['auto','rgb','bgr'], default='auto')
    p.add_argument('--prompt', help='Sostituzione esplicita della didascalia (default prompt originale)')
    p.add_argument('--montage', type=Path, help='Opzionale: MP4 originale 1440x768; sostituisce solo il pannello E2')
    a = p.parse_args()
    if a.fps <= 0 or a.side < 112 or a.side % 2:
        p.error('--fps deve essere positivo; --side deve essere pari e >=112')
    files = sorted(a.root.rglob('*.pkl'))
    if a.list:
        for f in files: print(f.stem, f)
        print(f'Totale: {len(files)} PKL')
        return
    if not a.episode: p.error('Specificare --episode oppure --list')
    ep = Path(a.episode).expanduser()
    if ep.is_file():
        src = ep
    else:
        matches = [f for f in files if f.name == a.episode or f.stem == a.episode]
        if len(matches) != 1:
            p.error(f'{a.episode}: {len(matches)} corrispondenze; usare path esatto')
        src = matches[0]
    obj, records, prompt = load_episode(src, a.prompt)
    out = a.output or Path.cwd() / 'plays_videos' / (src.stem + ('_montaggio.mp4' if a.montage else '.mp4'))
    print(f'PKL: {src}\nPrompt: {prompt}\nFrame: {len(records)}\nOrdine colore: {a.color_order}', flush=True)
    print('Chiavi obs:', ', '.join(get_obs(records[0]).keys()), flush=True)
    if a.montage:
        # Geometria misurata sul video Elementi multimediali1.mp4 condiviso.
        cap = cv2.VideoCapture(str(a.montage))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or (width,height) != (1440,768) or fps <= 0:
            cap.release(); raise ValueError('Il montaggio deve essere il video originale 1440x768')
        side = 229; band = caption(prompt, 458, 71)
        # Non alterare gli altri pannelli. Mantiene durata e FPS del montaggio.
        # Il nuovo episodio viene distribuito sull'intera durata, conservando l'ordine.
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            cap.release(); raise ValueError('Numero frame del montaggio sconosciuto')
        def frames():
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok: break
                k = min(len(records)-1, round(i*(len(records)-1)/max(1,n-1)))
                frame[52:352,850:1308] = render(records[k], band, side, a.color_order)
                yield frame
                i += 1
        try:
            write_video(frames(), out, width, height, fps)
        finally:
            cap.release()
        print('E2 adattato alla durata del montaggio; gli altri riquadri non modificati nel compositing.')
    else:
        side = a.side; bh = round(side*0.31/2)*2
        band = caption(prompt, 2*side, bh)
        write_video((render(r,band,side,a.color_order) for r in records),out,side*2,side+bh,a.fps)
        print(f'Durata: {len(records)/a.fps:.2f} s (riproduzione a {a.fps:g} campioni/s)')
    print('Video:', out.resolve())


if __name__ == '__main__':
    main()
