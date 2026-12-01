"""Shared helpers: settings, paths, seeds, logging and the demo watermark."""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
WATERMARK = "SYNTHETIC DEMO DATA - not a result"


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Read 03_configs/config.yaml (or the given file) and resolve paths from the repository root."""
    cfg_path = Path(path) if path else ROOT / "03_configs" / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: (ROOT / v) for k, v in cfg["paths"].items()}
    for p in cfg["paths"].values():
        p.mkdir(parents=True, exist_ok=True)
    return cfg


def set_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def data_dir(cfg: dict) -> Path:
    """Demo mode reads synthetic tables. Real mode reads the downloaded OULAD files."""
    return cfg["paths"]["synthetic"] if cfg["mode"] == "demo" else cfg["paths"]["raw"]


def say(msg: str) -> None:
    print(msg, flush=True)


def next_step(msg: str) -> None:
    print(f"\nNext: {msg}", flush=True)


def stop(msg: str) -> None:
    print(f"\nSTOP: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def stamp(cfg: dict) -> str:
    """Text stamped on every table and figure in demo mode."""
    return WATERMARK if cfg["mode"] == "demo" else ""


def cli_config() -> dict:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="path to the settings file")
    args, _ = ap.parse_known_args()
    return load_config(args.config)
