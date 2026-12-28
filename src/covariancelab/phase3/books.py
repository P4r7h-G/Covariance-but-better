"""Fixed book-generation rules. Books are not revised after results are seen."""
from __future__ import annotations

import numpy as np

from ..derivatives.contracts import Contract

BOOKS = ("relative_value", "broad_market", "sector", "diversified", "mixed")


def make_book(kind: str, n: int, rng: np.random.Generator) -> tuple[list[Contract], np.ndarray]:
    if kind not in BOOKS:
        raise ValueError(kind)
    contracts: list[Contract] = []
    qty: list[float] = []

    def add(c, q):
        contracts.append(c)
        qty.append(float(q))

    if kind == "relative_value":
        add(Contract("exchange", (0, 1), 0.25), 1.0)
        add(Contract("exchange", (2, 3), 0.25), -1.0)
        add(Contract("spread", (0, 2), 0.5, strike=0.0), 1.0)
    elif kind == "broad_market":
        w = np.full(n, 1.0 / n)
        add(Contract("basket", tuple(range(n)), 0.25, strike=100.0, weights=tuple(w)), 1.0)
        add(Contract("call", (0,), 0.25, strike=100.0), -0.5)
    elif kind == "sector":
        k = min(5, n)
        w = np.full(k, 1.0 / k)
        add(Contract("basket", tuple(range(k)), 0.25, strike=100.0, weights=tuple(w)), 1.0)
        add(Contract("exchange", (0, 1), 0.25), 1.0)
    elif kind == "diversified":
        for i in range(min(6, n)):
            add(Contract("call", (i,), 0.25, strike=100.0), 1.0 if i % 2 == 0 else -1.0)
        w = np.full(n, 1.0 / n)
        add(Contract("basket", tuple(range(n)), 0.5, strike=100.0, weights=tuple(w)), 1.0)
    else:
        add(Contract("exchange", (0, 1), 0.25), 1.0)
        w = np.full(n, 1.0 / n)
        add(Contract("basket", tuple(range(n)), 0.25, strike=100.0, weights=tuple(w)), -1.0)
        add(Contract("call", (n - 1,), 0.5, strike=100.0), 1.0)
    # signs are part of the fixed rule; rng is accepted so callers can pass a stream without using it
    _ = rng
    return contracts, np.asarray(qty, float)
