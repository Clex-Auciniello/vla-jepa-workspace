#!/usr/bin/env python3
"""Render trusted VLA-JEPA rollout PKLs as FRONT | GRIPPER MP4s, without text.

raw: original camera observations from AIControllerNode (BGR uint8 arrays).
model-input: saved preprocessed observations (RGB uint8 arrays).
preprocessed: dataset PKLs with RGB uint8 arrays under original camera keys.
Compressed images are decoded with OpenCV (BGR). Use the same Python environment
and PYTHONPATH as the existing renderer to import the pickled Trajectory class.
Never unpickle untrusted files.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

FRONT_KEYS = ("camera_front_image", "front_camera_image")
GRIPPER_KEYS = ("camera_gripper_image", "gripper_camera_image")
VIEW_CONFIG = {
    "raw": (FRONT_KEYS, GRIPPER_KEYS, "bgr"),
    "model-input": (("cropped_image",), ("cropped_gripper_image",), "rgb"),
    "preprocessed": (FRONT_KEYS, GRIPPER_KEYS, "rgb"),
}


def get_observation(traj, index: int) -> dict:
    if hasattr(traj, "get") and not isinstance(traj, dict):
        try:
            step = traj.get(index, decompress=False)
        except TypeError:
            step = traj.get(index)
    else:
        step = traj[index]
    if isinstance(step, dict):
        obs = step.get("obs", step.get("observation"))
    elif isinstance(step, (tuple, list)) and step:
        obs = step[0]
    else:
        raise TypeError(f"Unsupported trajectory step {index}: {type(step)}")
    if not isinstance(obs, dict):
        raise TypeError(f"Step {index}: expected observation dict; got {type(obs)}")
    return obs


def image_from_obs(obs: dict, keys: tuple[str, ...], path: Path, index: int):
    for key in keys:
        if key in obs and obs[key] is not None:
            return obs[key]
    raise KeyError(f"{path} frame {index}: none of {keys}; keys={list(obs)}")


def to_bgr(value, size: int, array_color_order: str, swap_decoded: bool) -> np.ndarray:
    compressed = False
    if isinstance(value, (bytes, bytearray, memoryview)):
        bgr = cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_COLOR)
        compressed = True
    else:
        arr = np.asarray(value)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            if arr.dtype != np.uint8:
                raise ValueError(f"Expected uint8 image; received {arr.dtype}")
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if array_color_order == "rgb" else arr
        elif arr.dtype == np.uint8 and (arr.ndim == 1 or (arr.ndim == 2 and 1 in arr.shape)):
            bgr = cv2.imdecode(arr.reshape(-1), cv2.IMREAD_COLOR)
            compressed = True
        else:
            raise ValueError(f"Unsupported image shape={arr.shape}, dtype={arr.dtype}")
    if bgr is None:
        raise ValueError("Could not decode compressed image")
    if compressed and swap_decoded:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
    if bgr.shape[:2] != (size, size):
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(bgr)


def render(path: Path, output_dir: Path, fps: float, size: int,
           image_source: str, array_color_order: str | None,
           swap_decoded: bool, overwrite: bool) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        payload = pickle.load(stream)  # Trusted local files only!
    traj = payload["traj"] if isinstance(payload, dict) and "traj" in payload else payload
    count = int(traj.T) if hasattr(traj, "T") else len(traj)
    if count < 1:
        raise ValueError(f"{path}: no frames")

    front_keys, gripper_keys, default_order = VIEW_CONFIG[image_source]
    color_order = array_color_order or default_order
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_front_gripper" if image_source == "raw" else f"_front_gripper_{image_source.replace('-', '_')}"
    # Include the task folder to avoid collisions between task_XX/traj_000.pkl.
    prefix = f"{path.parent.name}_" if path.parent.name.startswith("task_") else ""
    out = output_dir / f"{prefix}{path.stem}{suffix}.mp4"
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists; use --overwrite to replace it")
    tmp = out.with_name(out.stem + ".partial.mp4")
    width, height = size * 2, size
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        writer.release()
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not open MP4 writer: {tmp}")

    try:
        try:
            for index in range(count):
                obs = get_observation(traj, index)
                front = to_bgr(image_from_obs(obs, front_keys, path, index), size, color_order, swap_decoded)
                gripper = to_bgr(image_from_obs(obs, gripper_keys, path, index), size, color_order, swap_decoded)
                writer.write(np.ascontiguousarray(np.hstack((front, gripper))))
        finally:
            writer.release()
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    print(f"OK {out} | {count} frames | {width}x{height} | {fps:g} fps")
    print(f"   Source: {image_source}; ndarray colors: {color_order.upper()}; no text")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render VLA-JEPA rollout PKLs as FRONT | GRIPPER without text")
    parser.add_argument("--pkl", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--size", type=int, default=224, help="Square size of each view (even integer)")
    parser.add_argument("--image-source", choices=VIEW_CONFIG, default="raw",
                        help="raw rollout cameras (default), model-input saved crops, or RGB preprocessed dataset")
    parser.add_argument("--array-color-order", choices=("rgb", "bgr"), default=None,
                        help="Override channel order for uncompressed arrays only")
    parser.add_argument("--swap-decoded-channels", action="store_true",
                        help="Only if compressed images were encoded with swapped red/blue channels")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0 or args.size <= 0 or args.size % 2:
        parser.error("--fps must be positive and finite; --size must be a positive even integer")
    for path in args.pkl:
        render(path, args.output_dir, args.fps, args.size, args.image_source,
               args.array_color_order, args.swap_decoded_channels, args.overwrite)


if __name__ == "__main__":
    main()
