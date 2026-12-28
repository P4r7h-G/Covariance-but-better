"""Repeated wall-clock timing. A laptop timing is not a latency claim."""
from __future__ import annotations

import time
from collections.abc import Callable


def time_call(fn: Callable, repeats: int = 5) -> dict:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    samples.sort()
    return {"median_seconds": samples[len(samples) // 2], "repeats": repeats, "samples": samples}
