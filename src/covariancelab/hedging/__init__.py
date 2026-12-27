"""Self-financing discrete delta hedging of a short European option.

Timeline for day t: observe S_t, trade to delta_t, pay costs, accrue interest on cash overnight, receive
dividends on the holding, move to S_{t+1}. delta_t may use information up to and including day t only.
"""
from __future__ import annotations

import numpy as np

from ..derivatives import analytic as an
from ..derivatives.contracts import Contract, Market, delta


def hedge_ledger(S, D, premium, payoff, r, q, dt, cost=0.0):
    """Explicit daily cash account. S: (H+1, k) prices; D: (H, k) holdings over [t, t+1)."""
    S, D = np.asarray(S, float), np.asarray(D, float)
    q = np.broadcast_to(np.asarray(q, float), S.shape[1:])
    cash, pos, rows = float(premium), np.zeros(S.shape[1]), []
    paid = turnover = 0.0
    for t in range(len(D)):
        trade = D[t] - pos
        fee = cost * float(np.abs(trade) @ S[t])
        cash += -float(trade @ S[t]) - fee
        pos = D[t]
        turnover += float(np.abs(trade) @ S[t])
        paid += fee
        rows.append({"day": t, "cash": cash, "stock": float(pos @ S[t]), "fee": fee})
        cash = cash * np.exp(r * dt) + float((pos * S[t + 1]) @ np.expm1(q * dt))
    fee = cost * float(np.abs(pos) @ S[-1])
    turnover += float(np.abs(pos) @ S[-1])
    cash += float(pos @ S[-1]) - fee
    rows.append({"day": len(D), "cash": cash, "stock": 0.0, "fee": fee})
    return {"pnl": cash - float(payoff), "costs": paid + fee, "turnover": turnover, "ledger": rows}


def hedge_pnl(S, D, premium, payoff, r, q, dt):
    """Vectorised equivalent: (zero-cost P&L, future value of turnover, turnover).

    P&L at proportional cost c is pnl0 - c * fv_turnover, because costs do not feed back into deltas.
    """
    S, D = np.asarray(S, float), np.asarray(D, float)
    H = len(D)
    q = np.broadcast_to(np.asarray(q, float), S.shape[1:])
    trades = np.diff(np.vstack([np.zeros(S.shape[1]), D, np.zeros(S.shape[1])]), axis=0)
    g = np.exp(r * dt * np.arange(H, -1, -1))
    div = (D * S[1:]) @ np.expm1(q * dt)
    gross = np.abs(trades * S).sum(1)
    pnl0 = premium * g[0] - ((trades * S).sum(1) * g).sum() + (div * g[1:]).sum() - payoff
    return float(pnl0), float(gross @ g), float(gross.sum())


def delta_path(c: Contract, S: np.ndarray, covs: list[np.ndarray], owner: np.ndarray, r, q, dt) -> np.ndarray:
    """Deltas on days 0..H-1. ``covs[owner[t]]`` is the annualised covariance known on day t."""
    H = len(S) - 1
    X = S[:H][:, c.idx]
    tau = dt * np.arange(H, 0, -1)
    qv = np.broadcast_to(np.asarray(q, float), (S.shape[1],))[c.idx]
    V = np.array([c.sub(m) for m in covs])[owner]
    if c.kind == "call":
        return an.bs_delta(X[:, 0], c.strike, V[:, 0, 0], tau, r, qv[0])[:, None]
    if c.kind == "exchange":
        v = np.maximum(an.exchange_variance(V[:, 0, 0], V[:, 1, 1], V[:, 0, 1]), 0)
        return np.column_stack(an.margrabe_deltas(X[:, 0], X[:, 1], v, tau, qv[0], qv[1]))
    if c.kind == "spread":
        return np.column_stack(an.spread_call(X[:, 0], X[:, 1], c.strike, V[:, 0, 0], V[:, 1, 1], V[:, 0, 1], tau, r,
                                              qv[0], qv[1], with_delta=True)[1:])
    return np.array([delta(c, Market(S[t], r, q), covs[owner[t]], tau[t]) for t in range(H)])


def hold_between_rebalances(D: np.ndarray, every: int) -> np.ndarray:
    """Keep the last traded delta until the next rebalancing day."""
    return D[(np.arange(len(D)) // every) * every]
