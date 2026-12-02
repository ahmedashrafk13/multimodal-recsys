"""Paths and global settings. Everything is relative to the repo root unless MMREC_DATA is set."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MMREC_DATA", ROOT / "data"))
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ARTIFACTS = Path(os.environ.get("MMREC_ARTIFACTS", ROOT / "artifacts"))
RESULTS = ROOT / "results"


def ds_dir(dataset: str) -> Path:
    return PROCESSED / dataset


def art_dir(dataset: str, *parts: str) -> Path:
    p = ARTIFACTS.joinpath(dataset, *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() and not os.environ.get("MMREC_CPU") else "cpu")
