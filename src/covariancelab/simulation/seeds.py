"""Deterministic, non-overlapping random streams for each data split."""
from __future__ import annotations

import zlib

import numpy as np

SPLITS = {"train": 1, "validation": 2, "test": 3, "reference": 4}


def rng_for(master_seed: int, split: str, *keys) -> np.random.Generator:
    """Independent generator for (split, keys). Keys may be strings or integers."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    k = [zlib.crc32(str(x).encode()) for x in keys]
    return np.random.default_rng(np.random.SeedSequence([int(master_seed), SPLITS[split], *k]))
