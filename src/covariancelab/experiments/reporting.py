"""Fill report templates with numbers read from result files.

Templates live in reports/templates. ``{{ expression }}`` is evaluated with the lookup helpers below, so no
result is typed into prose. A missing result raises an error instead of leaving a gap.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from ..config import Paths, find_root
from ..covariance.registry import labels
from .figures import NICE, REG

TARGETS = {"README.md": "README.md", "research_report.md": "reports/research_report.md",
           "limitations.md": "reports/limitations.md", "two_page_summary.md": "reports/two_page_summary.md"}


def pct(x, d=1):
    return f"{100 * x:+.{d}f}%"


def ci(r):
    return f"{pct(r['pct'])} (95% CI {pct(r['pct_lo'])} to {pct(r['pct_hi'])})"


def pv(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


class Results:
    def __init__(self, run="research"):
        self.P, self.lab = Paths(run), labels()
        self._c = {}

    def t(self, name, run=None):
        key = (name, run)
        if key not in self._c:
            self._c[key] = pd.read_csv((Paths(run) if run else self.P).tables / f"{name}.csv")
        return self._c[key]

    def meta(self, name, run=None):
        return json.loads(((Paths(run) if run else self.P).meta / name).read_text(encoding="utf-8"))

    def one(self, df, **kw):
        for k, v in kw.items():
            df = df[df[k] == v]
        if len(df) != 1:
            raise KeyError(f"expected one row for {kw}, found {len(df)}")
        return df.iloc[0]

    # lookups
    def prim(self, i):
        return self.one(self.t("primary"), id=i)

    def sec(self, i):
        return self.one(self.t("secondary"), id=i)

    def sens(self, cut, level, b):
        s = self.t("sensitivity")
        return self.one(s[s.level.astype(str) == str(level)], cut=cut, b=b)

    def est(self, a, b="lw_cc", scope="all"):
        return self.one(self.t("all_estimators"), a=a, b=b, scope=scope)

    def abl(self, components, metric="pricing"):
        return self.one(self.t("ablation"), components=components, metric=metric)

    def hedge(self, a, b="lw_cc", scope="all", bps=0.0, every=1):
        h = self.t("hedging_comparisons").drop_duplicates(["a", "b", "scope", "cost_bps", "rebalance"])
        return self.one(h, a=a, b=b, scope=scope, cost_bps=bps, rebalance=every)

    def hist(self, a, b, metric="pricing", bps=0.0):
        return self.one(self.t("comparisons", "historical"), a=a, b=b, metric=metric, cost_bps=bps)

    def reg(self, model, term):
        return self.one(self.t("explanation_regressions"), model=model, term=term)

    def infl(self, metric, a, b, scope):
        return self.one(self.t("influence", "historical"), metric=metric, a=a, b=b, scope=scope)

    def cells(self, regime, family, col):
        """Mean over asset counts of one column of the explanation table."""
        e = self.t("explanation_cells")
        return float(e[(e.regime == regime) & (e.family == family)][col].mean())

    def rg(self, estimator, regime):
        """Pricing RMSE change vs Ledoit-Wolf in one regime."""
        s = self.t("score_by_regime")
        s = s[s.regime == regime].set_index("estimator").mean_log_rmse
        return float(np.expm1(s[estimator] - s["lw_cc"]))

    def frob(self, estimator):
        return float(self.one(self.t("frobenius_vs_pricing"), estimator=estimator).frobenius_vs_lw_cc_pct)

    def rank_corr(self, a, b):
        return float(self.t("explanation_cells")[[a, b]].corr(method="spearman").iloc[0, 1])

    def rmse(self, regime, family, estimator):
        p = self.t("pricing_summary")
        return float(p[(p.stage == "core") & (p.regime == regime) & (p.family == family) & (p.estimator == estimator)].rmse.mean())

    def minutes(self, name, run=None):
        return round(self.meta(name, run)["wall_seconds"] / 60)

    # tables
    def intensity_table(self):
        rows = [[REG[r], NICE[f], *(f"{self.cells(r, f, c):.2f}" for c in ("lambda_price_oracle", "lambda_frob_oracle", "lw_lambda")),
                 pct(self.cells(r, f, "gain_pct"), 0)]
                for r in ("constant_corr", "factor", "sector_block", "high_corr_pairs")
                for f in ("exchange_within", "exchange_across", "basket_equal")]
        return self.table(rows, ["Regime", "Payoff", "ORACLE price intensity", "ORACLE Frobenius intensity",
                                 "Ledoit-Wolf estimate", "Pricing RMSE change"])

    def regime_matrix(self, ests):
        s = self.t("score_by_regime").pivot(index="estimator", columns="regime", values="mean_log_rmse")
        d = np.expm1(s - s.loc["lw_cc"])
        return self.table([[self.lab[e], *(pct(d.loc[e, r], 0) for r in REG)] for e in ests], ["Estimator", *REG.values()])

    def table(self, rows, head):
        out = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        return "\n".join(out + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])

    def regime_table(self):
        s, bs = self.t("sensitivity"), list(self.t("primary").b)
        rows = [[REG[k], *(ci(self.sens("regime", k, b)) for b in bs)] for k in s[s.cut == "regime"].level.unique()]
        return self.table(rows, ["Regime", *(f"vs {self.lab[b]}" for b in bs)])

    def cut_table(self, cut, name=str):
        s, bs = self.t("sensitivity"), list(self.t("primary").b)
        rows = [[name(k), *(ci(self.sens(cut, k, b)) for b in bs)] for k in s[s.cut == cut].level.unique()]
        return self.table(rows, [cut.replace("_", " ").capitalize(), *(f"vs {self.lab[b]}" for b in bs)])

    def family_table(self):
        return self.cut_table("family", NICE.get)

    def secondary_table(self):
        return self.table([[r.id, r.claim, r.metric, ci(r), pv(r.p_holm), r.outcome] for _, r in self.t("secondary").iterrows()],
                          ["", "Claim", "Metric", "Change in RMSE", "Holm p", "Outcome"])

    def ablation_table(self):
        a = self.t("ablation")
        ms = [m for m in ("pricing", "pricing_static", "pricing_dynamic") if m in set(a.metric)]
        return self.table([[c, *(ci(self.abl(c, m)) for m in ms)] for c in a.components.unique()],
                          ["Components", "All regimes", "Static", "Dynamic"][: len(ms) + 1])

    def estimator_table(self):
        a = self.t("all_estimators")
        a = a[(a.b == "lw_cc") & ((a.scope == "all") | (a.group == "ORACLE"))].sort_values("pct")
        return self.table([[r.label, r.group, ci(r)] for _, r in a.iterrows()], ["Estimator", "Group", "Pricing RMSE vs Ledoit-Wolf CC"])

    def hedge_table(self):
        h = self.t("hedging_comparisons")
        h = h[(h.scope == "all") & (h.b == "lw_cc") & (h.cost_bps == 0) & (h.rebalance == 1)].sort_values("pct")
        return self.table([[self.lab[r.a], ci(r)] for _, r in h.iterrows()], ["Estimator", "Hedging RMSE vs Ledoit-Wolf CC"])

    def cost_table(self, a):
        h = self.t("hedging_comparisons")
        rows = [[f"{b:g}", *(ci(self.hedge(a, bps=b, every=f)) for f in (1, 5))] for b in sorted(h.cost_bps.unique())]
        return self.table(rows, ["Cost (bps)", "Daily rebalancing", "Every 5 days"])

    def hist_table(self):
        h = self.t("comparisons", "historical")
        return self.table([[{"pricing": "Forecast (price units)", "hedging": "Hedging P&L"}[r.metric], f"{r.cost_bps:g}",
                            f"{self.lab[r.a]} vs {self.lab[r.b]}", ci(r), pv(r.p_holm)] for _, r in h.iterrows()],
                          ["Outcome", "Cost (bps)", "Comparison", "Change in RMSE", "Holm p"])

    def first_order_table(self):
        f = self.t("first_order")
        f = f[f.estimator == "lw_cc"]
        return self.table([[NICE[r.family], f"{r.actual_rmse:.3f}", f"{r.first_order_rmse:.3f}", f"{100 * r.residual_share:.0f}%"]
                           for _, r in f.iterrows()], ["Payoff", "Actual RMSE", "First-order RMSE", "Residual / actual"])

    def regression_table(self):
        return self.table([[r.model, r.term, f"{100 * r.coef_per_sd:+.1f}", f"{100 * r.se_clustered:.1f}", f"{r.r2:.2f}"]
                           for _, r in self.t("explanation_regressions").iterrows()],
                          ["Model", "Term (per 1 s.d.)", "Log-points x 100", "Clustered s.e.", "R2"])


def build_reports():
    root, R = find_root(), Results()
    ns = {k: getattr(R, k) for k in dir(R) if not k.startswith("__")}
    ns.update(ci=ci, pct=pct, pv=pv, REG=REG, NICE=NICE, A=R.meta("analysis.json"), PROT=R.meta("protocol.json"),
              SEAL=R.meta("protocol_seal.json"), RUN=R.meta("run_test.json"), INF=R.meta("influence.json", "historical"),
              HQ=R.meta("data_quality.json", "historical"), HP=R.meta("protocol.json", "historical"),
              HR=R.meta("run.json", "historical"), min=min, max=max,
              len=len, abs=abs, int=int, sorted=sorted, round=round)
    for src, dst in TARGETS.items():
        f = root / "reports" / "templates" / src
        if not f.exists():
            continue
        txt = re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m.group(1).strip(), {"__builtins__": {}}, ns)), f.read_text(encoding="utf-8"))
        (root / dst).write_text(txt, encoding="utf-8", newline="\n")
        print("wrote", dst)
