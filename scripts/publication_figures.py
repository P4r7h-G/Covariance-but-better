"""Publication figures from saved confirmation tables. Does not rerun experiments."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, RED, GREY, GREEN = "#1f5a92", "#b4452c", "#5c6570", "#3d7f5f"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def phase1():
    labels = ["Pricing vs\nLedoit-Wolf", "Pricing vs\nDCC-GARCH", "Hedging vs\nLedoit-Wolf", "Hedging vs\nDCC-GARCH"]
    pct = [-9.0, -4.5, -1.9, 1.5]
    lo = [-9.2, -4.9, -2.2, 1.0]
    hi = [-8.8, -4.1, -1.6, 1.9]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [GREEN if v < 0 else RED for v in pct]
    ax.barh(y, pct, color=colors, height=0.62)
    ax.errorbar(pct, y, xerr=[np.array(pct) - np.array(lo), np.array(hi) - np.array(pct)], fmt="none", ecolor="#222", capsize=3)
    ax.axvline(0, color="#222", lw=0.8)
    ax.axvline(-5, color=GREY, ls="--", lw=0.9, label="5% pricing threshold")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Change in RMSE, percent (negative favours derivative-specific shrinkage)")
    ax.set_title("Phase I: simulated pricing and hedging")
    ax.legend(frameon=False, loc="lower right")
    fig.text(0.01, -0.02, "Synthetic contracts. Source: results/tables/research/primary.csv and reports/research_report.md.", fontsize=8, color=GREY)
    save(fig, "phase1_pricing_hedging.png")


def phase2_distortion():
    d = pd.read_csv(ROOT / "results/tables/phase2_research/confirmation/decomposition.csv")
    d = d[(d.stage == "core") & (d.estimator.isin(["lw_cc", "direct_sample", "nls"]))]
    g = d.groupby(["rho", "estimator"], as_index=False)[["bias2", "variance", "mse"]].mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, color in (("lw_cc", RED), ("nls", BLUE), ("direct_sample", GREEN)):
        s = g[g.estimator == name].sort_values("rho")
        ax.plot(s.rho, np.sqrt(s.mse), marker="o", color=color, label=name)
    ax.set_xlabel("True pair correlation")
    ax.set_ylabel("Square root of mean squared error")
    ax.set_title("Phase II: error as correlation approaches one")
    ax.legend(frameon=False)
    fig.text(0.01, -0.02, "Synthetic confirmation paths. Source: results/tables/phase2_research/confirmation/decomposition.csv.", fontsize=8, color=GREY)
    save(fig, "phase2_error_by_correlation.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    s = g[g.estimator == "lw_cc"].sort_values("rho")
    ax.plot(s.rho, s.bias2 / s.mse, marker="o", color=RED, label="Bias share of MSE")
    ax.plot(s.rho, s.variance / s.mse, marker="o", color=BLUE, label="Variance share of MSE")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("True pair correlation")
    ax.set_ylabel("Share of mean squared error")
    ax.set_title("Phase II: bias and variance of constant-correlation shrinkage")
    ax.legend(frameon=False)
    fig.text(0.01, -0.02, "Synthetic confirmation paths. The primary high-correlation comparison reported a 95.9% bias share.", fontsize=8, color=GREY)
    save(fig, "phase2_bias_variance.png")


def phase2_ranking():
    r = pd.read_csv(ROOT / "results/tables/phase2_research/confirmation/ranking.csv")
    keep = ["direct_garch", "direct_sample", "ds_combined", "nls", "lw_cc"]
    r = r[r.estimator.isin(keep)].set_index("estimator").loc[keep]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [GREEN, GREEN, BLUE, BLUE, RED]
    ax.barh(r.label, 100 * r.pct_vs_direct_sample, color=colors)
    ax.axvline(0, color="#222", lw=0.8)
    ax.set_xlabel("Pricing RMSE relative to direct sample variance, percent")
    ax.set_title("Phase II: direct variance versus covariance estimators")
    fig.text(0.01, -0.04, "Synthetic confirmation, correlation at least 0.90. Negative is better than direct sample variance.", fontsize=8, color=GREY)
    save(fig, "phase2_direct_vs_covariance.png")


def phase3():
    labels = ["Direct GARCH", "Ridge selector", "Hindsight oracle"]
    vals = [0.18589015745361404, 0.1753658607040302, 0.13446304846588875]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(labels, vals, color=[BLUE, GREEN, GREY])
    ax.set_ylabel("Primary loss")
    ax.set_title("Phase III: confirmation loss on 5,400 simulated paths")
    fig.text(0.01, -0.02, "Primary loss is RMSE of relative payoff-relevant variance error. The oracle is not deployable.", fontsize=8, color=GREY)
    save(fig, "phase3_selector_comparison.png")

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.errorbar([5.66], [0], xerr=[[5.66 - 4.74], [6.58 - 5.66]], fmt="o", color=GREEN, capsize=4)
    ax.axvline(0, color="#222", lw=0.8)
    ax.axvline(5, color=RED, ls="--", label="5% practical threshold")
    ax.set_yticks([])
    ax.set_xlabel("Selector improvement versus direct GARCH, percent")
    ax.set_title("Phase III: 95% interval and the 5% threshold")
    ax.legend(frameon=False)
    fig.text(0.01, -0.08, "Interval 4.7% to 6.6%. It supports an improvement and does not clear the full 5% threshold.", fontsize=8, color=GREY)
    save(fig, "phase3_confidence_interval.png")


if __name__ == "__main__":
    phase1()
    phase2_distortion()
    phase2_ranking()
    phase3()
    print("wrote", OUT)
