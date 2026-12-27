"""Static figures built only from result tables."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import Paths  # noqa: E402
from ..covariance.registry import ABLATION, labels  # noqa: E402

BLUE, RED, GREY, GREEN = "#1f5a92", "#b4452c", "#8a8f98", "#3d7f5f"
NICE = {"exchange_within": "Exchange (same sector)", "exchange_across": "Exchange (cross sector)", "spread": "Spread",
        "basket_equal": "Equal-weight basket", "basket_concentrated": "Concentrated basket", "call": "Single call",
        "worst_of": "Worst-of"}
REG = {"independent": "Independent", "constant_corr": "Constant correlation", "sector_block": "Sector blocks",
       "factor": "Factor", "high_corr_pairs": "High-corr. pairs", "student_t": "Student-t factor",
       "tv_factor_vol": "Time-varying factor vol.", "corr_switch": "Correlation switching", "shock": "Shock"}
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 180,
                     "axes.titleweight": "bold", "axes.titlesize": 10.5, "figure.constrained_layout.use": True})


def _forest(ax, names, t, color=BLUE, xlabel="Change in RMSE, % (negative = better)"):
    y = np.arange(len(t))[::-1]
    x, lo, hi = (100 * t[c].to_numpy() for c in ("pct", "pct_lo", "pct_hi"))
    col = color if isinstance(color, list) else [color] * len(t)
    for i in range(len(t)):
        ax.plot([lo[i], hi[i]], [y[i], y[i]], color=col[i], lw=1.8)
        ax.plot(x[i], y[i], "o", color=col[i], ms=4.5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, names)
    ax.set_xlabel(xlabel)


def make_figures(P: Paths) -> list[str]:
    P.make()
    rd = lambda n: pd.read_csv(P.tables / f"{n}.csv")
    lab = labels()
    done = []

    def save(fig, name):
        fig.savefig(P.figures / f"{name}.png")
        plt.close(fig)
        done.append(name)

    s, prim = rd("sensitivity"), rd("primary")
    fig, axes = plt.subplots(1, len(prim), figsize=(5.2 * len(prim), 4.6), squeeze=False)
    for ax, (_, p) in zip(axes[0], prim.iterrows()):
        r = s[(s.a == p.a) & (s.b == p.b) & (s.cut == "regime")]
        t = pd.concat([pd.DataFrame([p]), r])
        _forest(ax, ["POOLED"] + [REG.get(x, x) for x in r.level], t, [RED] + [BLUE] * len(r))
        ax.axvspan(-5, 5, color=GREY, alpha=0.15, lw=0)
        ax.set_title(f"{lab[p.a]}\nvs {lab[p.b]}")
    save(fig, "primary_by_regime")

    a = rd("all_estimators")
    t = a[(a.b == "lw_cc") & ((a.scope == "all") | (a.group == "ORACLE"))].sort_values("pct")
    t = t[t.pct < 1.0]
    fig, ax = plt.subplots(figsize=(7.5, 0.27 * len(t) + 1.2))
    _forest(ax, list(t.label), t, [{"ORACLE": GREY, "derivative": RED, "conventional": BLUE}.get(g, GREEN) for g in t.group],
            "Pricing RMSE vs Ledoit-Wolf constant correlation, %")
    fig.suptitle("All estimators, sealed test, core cells\n(red derivative-specific, blue conventional, grey ORACLE)",
                 fontweight="bold", fontsize=10.5)
    save(fig, "all_estimators")

    fam = s[(s.cut == "family")]
    fig, axes = plt.subplots(1, len(prim), figsize=(5.2 * len(prim), 3.2), squeeze=False)
    for ax, (_, p) in zip(axes[0], prim.iterrows()):
        r = fam[(fam.a == p.a) & (fam.b == p.b)]
        _forest(ax, [NICE[x] for x in r.level], r)
        ax.set_title(f"By payoff, vs {lab[p.b]}")
    save(fig, "by_payoff")

    ab = rd("ablation")
    ab = ab[ab.metric.str.startswith("pricing")]
    fig, axes = plt.subplots(1, ab.metric.nunique(), figsize=(4.3 * ab.metric.nunique(), 3.2), sharey=True, squeeze=False)
    for ax, (m, g) in zip(axes[0], ab.groupby("metric", sort=False)):
        _forest(ax, list(g.components), g, xlabel="RMSE vs no components, %")
        ax.set_title({"pricing": "All regimes", "pricing_static": "Static regimes", "pricing_dynamic": "Dynamic regimes"}[m])
    save(fig, "ablation")

    e = rd("explanation_cells")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    for ax, (x, l) in zip(axes, (("eff_directions", "Effective covariance directions (log scale)"),
                                 ("intensity_gap", "Oracle price intensity minus Ledoit-Wolf intensity"))):
        for f, g in e.groupby("family"):
            ax.scatter(g[x], 100 * g.gain_pct, s=18, label=NICE[f])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel(l)
    axes[0].set_xscale("log")
    axes[0].set_ylabel("Pricing RMSE change vs Ledoit-Wolf, %")
    axes[1].legend(fontsize=7.5, frameon=False)
    fig.suptitle("What explains the gain? One point per regime, N and payoff (static regimes)", fontweight="bold", fontsize=10.5)
    save(fig, "explanation")

    h = rd("hedging_comparisons")
    h = h[(h.scope == "all") & (h.rebalance == 1) & (h.cost_bps == 0) & (h.b == "lw_cc")].sort_values("pct")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _forest(ax, [lab[x] for x in h.a], h, [GREY if "oracle" in x else BLUE for x in h.a],
            "Hedging RMSE vs Ledoit-Wolf constant correlation, %")
    ax.set_title("Daily delta hedging, no costs (grey: ORACLE covariance, a floor)")
    save(fig, "hedging_comparison")

    j = rd("pricing_vs_hedging")
    j = j[j.pricing_vs_lw_cc_pct < 1]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.scatter(100 * j.pricing_vs_lw_cc_pct, 100 * j.hedging_vs_lw_cc_pct, color=BLUE)
    for _, r in j.iterrows():
        ax.annotate(r.estimator, (100 * r.pricing_vs_lw_cc_pct, 100 * r.hedging_vs_lw_cc_pct), fontsize=7.5,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6)
    ax.set(xlabel="Pricing RMSE vs Ledoit-Wolf, %", ylabel="Hedging RMSE vs Ledoit-Wolf, %",
           title="Pricing gains and hedging gains")
    save(fig, "pricing_vs_hedging")

    f = rd("first_order")
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for fam_, g in f.groupby("family"):
        ax.scatter(g.actual_rmse, g.first_order_rmse, s=22, label=NICE[fam_])
    m = max(f.actual_rmse.max(), f.first_order_rmse.max()) * 1.05
    ax.plot([0, m], [0, m], color=GREY, lw=0.8)
    ax.set(xlabel="Actual pricing RMSE", ylabel="First-order (delta-method) RMSE", title="Delta-method accuracy")
    ax.legend(fontsize=7.5, frameon=False)
    save(fig, "first_order")
    print("figures:", ", ".join(done))
    return done
