"""Phase II charts, drawn from generated tables. Titles say whether the data are confirmatory."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import Paths  # noqa: E402
from .estimators import CANDIDATES, LABELS  # noqa: E402
from .theory import hedge_rmse_inflation, spread_variance  # noqa: E402

COL = {"lw_cc": "#b4452c", "lw_identity": "#d98b3a", "nls": "#7a5ba6", "factor_pca": "#8a8f98", "direct_sample": "#1f5a92",
       "direct_garch": "#3d7f5f", "dcc": "#5fa8a0", "ds_combined": "#c06c9b"}
STATUS = {"confirmation": "confirmation data", "validation": "validation data, not confirmatory",
          "development": "development data, not confirmatory", "rehearsal": "rehearsal, not evidence"}


def _axis(ax, x):
    ax.set_xscale("log")
    ax.set_xlim(max(1 - x) * 1.15, min(1 - x) * 0.85)
    ax.set_xticks(1 - x, [f"{v:g}" for v in x], rotation=45, fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("Correlation of the pair")
    ax.spines[["top", "right"]].set_visible(False)


def make_figures(cfg: dict, tag: str) -> list[str]:
    P = Paths(cfg["name"])
    T, F = P.tables / tag, P.figures / tag
    F.mkdir(parents=True, exist_ok=True)
    note = STATUS.get(tag, tag)
    sel = json.loads((P.meta / f"analysis_{tag}.json").read_text())["selection_used"]
    c = pd.read_parquet(T / "pricing_cells.parquet")
    core = c[(c.stage == "core") & (c.moneyness == "atm") & (c.reading == "native")]
    done = []

    def save(fig, name, title):
        fig.suptitle(f"{title}\n({note})", fontsize=11)
        fig.tight_layout()
        fig.savefig(F / f"{name}.png", dpi=160)
        plt.close(fig)
        done.append(str(F / f"{name}.png"))

    show = [e for e in ("lw_cc", "lw_identity", "nls", "dcc", "direct_sample", "direct_garch") if e in set(core.estimator)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for e in show:
        g = core[core.estimator == e].groupby("rho")[["rmse_bp", "rel_rmse"]].mean()
        for ax, k, s in ((axs[0], "rmse_bp", 1), (axs[1], "rel_rmse", 100)):
            ax.plot(1 - g.index, s * g[k], marker="o", ms=3.5, color=COL[e], label=LABELS[e])
    x = np.sort(core.rho.unique())
    for ax, t in zip(axs, ("Price RMSE, basis points of spot", "Price RMSE, % of the option price")):
        _axis(ax, x)
        ax.set_yscale("log")
        ax.set_ylabel(t)
    axs[1].legend(fontsize=7, frameon=False)
    save(fig, "error_by_correlation", "At-the-money exchange options: absolute and relative pricing error")

    inten = pd.read_csv(T / "intensities.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, vr, ttl in zip(axs, (1.0, 1.5), ("Equal volatilities (25%, 25%)", "Unequal volatilities (20%, 30%)")):
        g = core[(core.vr == vr) & (core.regime == "static") & (core.structure == "factor")]
        for e in ("lw_cc", "lw_identity", "nls", "direct_sample"):
            q = g[g.estimator == e].set_index("rho").var_bias_rel
            ax.plot(1 - q.index, 1 + q, marker="o", ms=3.5, color=COL[e], label=LABELS[e])
        s1, s2 = (0.25, 0.25) if vr == 1 else (0.2, 0.3)
        lam = inten[(inten.stage == "core") & (inten.vr == vr) & (inten.regime == "static") & (inten.structure == "factor")
                    ].set_index("rho").lambda_lw_cc
        q = g[g.estimator == "lw_cc"].set_index("rho").var_bias_rel
        implied = lam.index - q * spread_variance(s1, s2, q.index.to_numpy()) / (2 * lam * s1 * s2)
        rb = float(implied.loc[lam.index >= 0.95].mean())
        ax.plot(1 - lam.index, 1 + 2 * lam * (lam.index - rb) * s1 * s2 / spread_variance(s1, s2, lam.index.to_numpy()), "k--", lw=1,
                label=f"Formula: mean intensity, fitted target correlation {rb:.2f}")
        ax.axhline(1, color="grey", lw=0.8)
        _axis(ax, x)
        ax.set_yscale("log")
        ax.set_title(ttl, fontsize=10)
    axs[0].set_ylabel("Mean estimated variance / true variance")
    axs[0].legend(fontsize=7, frameon=False)
    save(fig, "shrinkage_bias", "Shrinkage inflates the spread variance, most of all when volatilities are equal")

    d = pd.read_csv(T / "decomposition.csv")
    d = d[d.stage == "core"].groupby(["estimator", "rho"])[["bias2", "variance"]].mean()
    who = ["lw_cc", "nls", "direct_sample", "direct_garch"]
    fig, axs = plt.subplots(1, len(who), figsize=(12, 3.8))
    for ax, e in zip(axs, who):
        g = d.loc[e]
        i = np.arange(len(g))
        ax.bar(i, g.variance, color="#9db8d2", label="Variance")
        ax.bar(i, g.bias2, bottom=g.variance, color="#b4452c", label="Squared bias")
        ax.set_xticks(i, [f"{r:g}" for r in g.index], rotation=60, fontsize=7)
        ax.set_title(LABELS[e], fontsize=8)
        ax.set_xlabel("Correlation", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Mean squared price error, bp$^2$")
    axs[0].legend(fontsize=8, frameon=False)
    save(fig, "bias_variance", "Bias-variance split of the price error (vertical scales differ)")

    p = pd.read_csv(T / "pricing_comparisons.csv")
    b = sel["strongest_direct"]
    p = p[(p.scope == "core, rho>=0.90") & (p.moneyness == "atm") & (p.reading == "native") & (p.b == b)].sort_values("pct")
    p = p[p.pct < 1]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(p) + 1.6))
    y = np.arange(len(p))
    ax.errorbar(100 * p.pct, y, xerr=[100 * (p.pct - p.pct_lo), 100 * (p.pct_hi - p.pct)], fmt="none", ecolor="grey", lw=1)
    ax.scatter(100 * p.pct, y, c=["#b4452c" if a in CANDIDATES else "#1f5a92" for a in p.a], s=26, zorder=3)
    ax.set_yticks(y, [l + (f"  [= {LABELS[s]}]" if isinstance(s, str) and s else "") for l, s in zip(p.label, p.same_as)], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"Price RMSE vs {LABELS[b]}, %\n(negative = better)")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "against_direct", "Correlation 0.90 and above. Red: new candidates. Off the chart: errors above +100%")

    h = pd.read_csv(T / "hedging_theory.csv")
    h = h[(h.rebalance == 1) & (h.vr == 1.0) & (h.regime == "static")]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    g = np.linspace(0, 1.0, 100)
    ax.plot(g, hedge_rmse_inflation(g, 63), "k-", lw=1.2, label=r"Theory: $\sqrt{1+n\,e^2(\pi-3)/\pi}$, n = 63")
    q = h[h.log_var_rmse < 1.0]
    for e in ("lw_cc", "lw_identity", "nls", "dcc", "direct_sample", "direct_garch"):
        z = q[q.estimator == e]
        ax.scatter(z.log_var_rmse, z.actual_inflation, s=18, color=COL[e], label=LABELS[e])
    ax.set_xlabel("RMS error in log variance (price error is proportional to this)")
    ax.set_ylabel("Hedging RMSE / RMSE with the true variance")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "hedging_theory", "Price error is first order in the variance error; hedging error is second order")
    return done
