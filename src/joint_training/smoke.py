"""Compatibilità con smoke precedente: delega a joint_training.train.

 python -m joint_training.smoke --config ... --mode train
 python -m joint_training.smoke --config ... --mode verify
"""
from __future__ import annotations
import argparse
import sys
from .train import main

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--mode", required=True, choices=("train", "verify"))
    args = p.parse_args()
    sys.argv = [sys.argv[0], "--config", args.config,
                "--smoke" if args.mode == "train" else "--smoke-verify"]
    main()
