"""Kalman filtering of latent factor log variances (quasi-maximum likelihood).

Model for one factor, in blocks of m days:

    y_b = h_b + e_b,          h_b = mu + phi (h_{b-1} - mu) + eta_b
    y_b = log( mean of f_t^2 over block b ) - [psi(m/2) - log(m/2)]

If f_t ~ N(0, exp(h_b)) inside the block, m * mean(f^2) / exp(h) is chi-square(m), so e_b has mean
zero and KNOWN variance psi'(m/2). It is log-chi-square, not Gaussian: treating it as Gaussian is the
Harvey-Ruiz-Shephard (1994) quasi-likelihood approximation. Larger m makes it milder (m=1 has noise
variance 4.93 and strong left skew; m=5 has 0.49) at the cost of assuming constant variance in a block.

Volatility dynamics enter through the state equation. A static linear-Gaussian factor model would have
a constant steady-state predictive covariance and could not do this.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.special import digamma, polygamma


def kalman_filter(y, F, H, Q, R, x0, P0):
    """General linear-Gaussian filter. Returns filtered and one-step predicted moments and log-likelihood."""
    y = np.asarray(y, float)
    y = y[:, None] if y.ndim == 1 else y        # a 1-D series is T scalar observations
    F, H, Q, R = (np.atleast_2d(np.asarray(m, float)) for m in (F, H, Q, R))
    x, P = np.atleast_1d(np.asarray(x0, float)), np.atleast_2d(np.asarray(P0, float))
    xs, Ps, xp, Pp, ll = [], [], [], [], 0.0
    for obs in y:
        xp.append(x)
        Pp.append(P)
        v = obs - H @ x
        S = H @ P @ H.T + R
        K = np.linalg.solve(S, H @ P).T
        x = x + K @ v
        I = np.eye(len(x)) - K @ H
        P = I @ P @ I.T + K @ R @ K.T           # Joseph form keeps P symmetric PSD
        ll += -0.5 * (len(v) * np.log(2 * np.pi) + np.linalg.slogdet(S)[1] + v @ np.linalg.solve(S, v))
        xs.append(x)
        Ps.append(P)
        x, P = F @ x, F @ P @ F.T + Q
    return {"x": np.array(xs), "P": np.array(Ps), "x_pred": np.array(xp), "P_pred": np.array(Pp),
            "x_next": x, "P_next": P, "loglik": float(ll)}


def block_log_variance(f: np.ndarray, m: int = 5) -> tuple[np.ndarray, float]:
    """Bias-corrected log block variances (most recent block ends at the last observation), noise variance."""
    n = len(f) // m
    v = np.mean(np.asarray(f[len(f) - n * m:]).reshape(n, m) ** 2, axis=1)
    y = np.log(np.maximum(v, 1e-300)) - (digamma(m / 2) - np.log(m / 2))
    return y, float(polygamma(1, m / 2))


@njit(cache=True)
def _ar1_filter(y, mu, phi, q, r):
    """Scalar filter in deviations from mu. Returns nll, last predicted mean/var, and paths."""
    n = y.shape[0]
    P = q / (1 - phi * phi)
    x = 0.0
    nll = 0.0
    xf, Pf, xp, Pp = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for t in range(n):
        xp[t], Pp[t] = x, P
        S = P + r
        v = y[t] - mu - x
        nll += 0.5 * (np.log(2 * np.pi * S) + v * v / S)
        K = P / S
        x = x + K * v
        P = P * (1 - K)
        xf[t], Pf[t] = x, P
        x = phi * x
        P = phi * phi * P + q
    return nll, x, P, xf, Pf, xp, Pp


@njit(cache=True)
def _fit(y, mu, r):
    """Coarse-to-fine grid over phi and the stationary standard deviation of h."""
    best = (1e300, 0.9, 0.3)
    dp, ds = 0.249, 0.75
    p0, s0 = 0.745, 0.75
    for it in range(5):
        if it > 0:
            p0, s0 = best[1], best[2]
        for i in range(-5, 6):
            p = min(max(p0 + dp * i / 5, 0.3), 0.995)
            for j in range(-5, 6):
                s = min(max(s0 + ds * j / 5, 0.0), 2.0)
                v = _ar1_filter(y, mu, p, s * s * (1 - p * p), r)[0]
                if v < best[0]:
                    best = (v, p, s)
        dp *= 0.4
        ds *= 0.4
    return best


def fit_logvar_model(y: np.ndarray, r: float) -> dict:
    """QML estimates of (phi, q); mu is set to the sample mean of y. Uses only the supplied window."""
    y = np.ascontiguousarray(y)
    mu = float(np.mean(y))
    nll, phi, sd = _fit(y, mu, r)
    return {"mu": mu, "phi": float(phi), "q": float(sd**2 * (1 - phi**2)), "r": r, "loglik": -float(nll)}


def logvar_filter(y: np.ndarray, p: dict) -> dict:
    """Filtered/predicted log variance and its uncertainty; ``next_*`` refer to the following block."""
    _, x, P, xf, Pf, xp, Pp = _ar1_filter(np.ascontiguousarray(y), p["mu"], p["phi"], p["q"], p["r"])
    return {"h": p["mu"] + xf, "P": Pf, "h_pred": p["mu"] + xp, "P_pred": Pp, "next_h": p["mu"] + x, "next_P": P}


def forecast_average_variance(f: np.ndarray, H: int, m: int = 5) -> tuple[float, dict]:
    """Average expected variance over the next H days, E[exp(h)] = exp(mean + var/2) at each step."""
    y, r = block_log_variance(f, m)
    p = fit_logvar_model(y, r)
    out = logvar_filter(y, p)
    k = np.arange(max(1, int(np.ceil(H / m))))
    d, stat = out["next_h"] - p["mu"], p["q"] / (1 - p["phi"] ** 2)
    mean = p["mu"] + p["phi"] ** k * d
    var = stat + p["phi"] ** (2 * k) * (out["next_P"] - stat)
    days = np.minimum(m, H - k * m)
    return float(np.average(np.exp(mean + 0.5 * var), weights=days)), p
