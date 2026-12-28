"""CovarianceLab dashboard. Run with: streamlit run app/streamlit_app.py

Research pages read generated files under results/. Interactive pages compute live, illustrative examples
and say so on the page.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from covariancelab.config import Paths  # noqa: E402
from covariancelab.covariance import dynamic, rmt, static  # noqa: E402
from covariancelab.covariance.registry import Workspace, estimate, labels  # noqa: E402
from covariancelab.derivatives import Contract, Market, delta, price  # noqa: E402
from covariancelab.evaluation.inference import expected_shortfall  # noqa: E402
from covariancelab.experiments.figures import NICE, REG  # noqa: E402
from covariancelab.sensitivities import (correlation_sensitivity, effective_directions,  # noqa: E402
                                         price_sensitivity)
from covariancelab.simulation import REGIMES, simulate  # noqa: E402
from covariancelab.state_space import block_log_variance, fit_logvar_model, logvar_filter  # noqa: E402

st.set_page_config(page_title="CovarianceLab", layout="wide")
BLUE, RED, GREY, GREEN = "#1f5a92", "#b4452c", "#8a8f98", "#3d7f5f"
LAB = labels()
ILLUSTRATIVE = "Illustrative live example with simulated inputs. It is not a research result."


# ---- helpers ------------------------------------------------------------------------------------
def run_name() -> str | None:
    for n in ("research", "quick"):
        if (Paths(n, ROOT).tables / "primary.csv").exists():
            return n
    return None


@st.cache_data
def table(run: str, name: str) -> pd.DataFrame:
    p = Paths(run, ROOT).tables / name
    return pd.read_parquet(p) if name.endswith(".parquet") else pd.read_csv(p)


@st.cache_data
def meta(run: str, name: str) -> dict:
    p = Paths(run, ROOT).meta / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def need_results() -> str:
    r = run_name()
    if r is None:
        st.warning("No generated results found. Run: python -m covariancelab run --config configs/quick.yaml")
        st.stop()
    if r == "quick":
        st.info("Showing the small demonstration run, which is too noisy to support conclusions.")
    return r


def layout(fig, h=380, x=None, y=None, title=None):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40 if title else 15, b=10), template="plotly_white",
                      xaxis_title=x, yaxis_title=y, title=title, legend=dict(orientation="h", y=-0.2))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch")


def forest(names, t, colors=None, h=None, x="Change in RMSE, % (negative = better)"):
    v, lo, hi = 100 * t.pct, 100 * t.pct_lo, 100 * t.pct_hi
    fig = go.Figure(go.Scatter(x=v, y=list(names), mode="markers", marker=dict(size=9, color=colors or BLUE),
                               error_x=dict(type="data", symmetric=False, array=hi - v, arrayminus=v - lo, color=GREY),
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.add_vline(x=0, line_width=1)
    fig.update_yaxes(autorange="reversed")
    return layout(fig, h or 90 + 26 * len(t), x)


def pct(x):
    return f"{100 * x:+.1f}%"


def interval(r):
    return f"{pct(r.pct)} (95% CI {pct(r.pct_lo)} to {pct(r.pct_hi)})"


def heat(M, title, lim=None):
    lim = lim or float(np.abs(M).max())
    return layout(go.Figure(go.Heatmap(z=M, colorscale="RdBu", zmid=0, zmin=-lim, zmax=lim, showscale=True)
                            ).update_yaxes(autorange="reversed"), 330, title=title)


def doc(name):
    p = ROOT / "reports" / name
    st.markdown(p.read_text(encoding="utf-8") if p.exists() else f"`reports/{name}` has not been generated yet.")


# ---- pages -----------------------------------------------------------------------------------------
def overview():
    st.title("The Economics of Covariance Estimation")
    st.markdown("**Should the estimator depend on the instrument, and can that choice be made before the outcome is observed?**")
    st.caption("Phase I changed the estimation objective. Phase II changed the estimation problem. Phase III changed the selection decision. Saved results only; this page does not rerun the experiments.")
    r = need_results()
    p, a = table(r, "primary.csv"), meta(r, "analysis.json")
    verdict = {"supported": "Supported", "small": "Detectable, but below the practical threshold",
               "not supported": "Not supported"}[a["primary_verdict"]]
    st.subheader("Pre-registered primary result")
    cols = st.columns(len(p) + 1)
    cols[0].metric("Verdict", verdict.split(",")[0])
    for c, (_, x) in zip(cols[1:], p.iterrows()):
        c.metric(f"Pricing RMSE vs {LAB[x.b]}", pct(x.pct))
        c.caption(f"95% CI {pct(x.pct_lo)} to {pct(x.pct_hi)}")
    st.caption(f"Candidate: {LAB[a['derivative_specific']]}. Both comparisons must succeed. Negative = lower error. "
               "Simulated markets with a known covariance; not observed option prices.")
    s = table(r, "sensitivity.csv")
    x = s[(s.cut == "regime") & (s.b == "lw_cc")]
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**The average hides a split by market structure**")
        show(forest([REG[k] for k in x.level], x))
    with right:
        st.markdown("**Secondary claims (Holm-adjusted)**")
        q = table(r, "secondary.csv")
        st.dataframe(pd.DataFrame({"Claim": q.claim, "Change": q.pct.map(pct), "Outcome": q.outcome}),
                     hide_index=True, width="stretch", height=390)
    st.subheader("How the research is organised")
    st.markdown(
        "1. **Simulate** markets whose true covariance is known.\n"
        "2. **Estimate** covariance from past returns only.\n"
        "3. **Value** options with each estimate and compare with an independent reference price.\n"
        "4. **Hedge** the same option on the same path with each estimate.\n"
        "5. **Test** once on sealed simulations, under a protocol fixed beforehand.")
    st.markdown("**Main limitations.** Results describe simulated markets and model-based hedges. No profitability is "
                "claimed, and no observed option prices are used in the experiments.")


def explorer():
    st.title("Derivative Explorer")
    st.caption(ILLUSTRATIVE)
    kinds = {"Single-stock call": "call", "Exchange option": "exchange", "Spread option": "spread",
             "Basket call": "basket", "Worst-of call": "worst_of"}
    with st.sidebar:
        kind = kinds[st.selectbox("Contract", list(kinds), index=1)]
        n = 3 if kind == "basket" else 1 if kind == "call" else 2
        S = [st.slider(f"Price {i + 1}", 50.0, 150.0, 100.0, 1.0) for i in range(n)]
        v = [st.slider(f"Volatility {i + 1}", 0.05, 0.80, 0.25 + 0.05 * i, 0.01) for i in range(n)]
        rho = st.slider("Correlation (all pairs)", -0.45 if n == 3 else -0.95, 0.99, 0.5, 0.01) if n > 1 else 0.0
        K = 0.0 if kind == "exchange" else st.slider("Strike", 0.0 if kind == "spread" else 50.0, 50.0 if kind == "spread"
                                                      else 150.0, 5.0 if kind == "spread" else 100.0, 1.0)
        T = st.slider("Maturity (years)", 0.02, 2.0, 0.25, 0.01)
        w = None
        if kind == "basket":
            raw = np.array([st.slider(f"Weight {i + 1}", 0.05, 1.0, 0.33, 0.01) for i in range(n)])
            w = tuple(raw / raw.sum())
    R = np.full((n, n), rho)
    np.fill_diagonal(R, 1)
    vol, S = np.array(v), np.array(S)
    cov = R * np.outer(vol, vol)
    c, m = Contract(kind, tuple(range(n)), T, K, w), Market(S, 0.03)
    G = price_sensitivity(c, m, cov).G
    a = st.columns(4)
    a[0].metric("Option value", f"{price(c, m, cov):.3f}")
    a[1].metric("Delta, asset 1", f"{delta(c, m, cov)[0]:.3f}")
    a[2].metric("Value change per +0.01 correlation", f"{0.01 * correlation_sensitivity(G, vol).sum():+.4f}")
    a[3].metric("Effective covariance directions", f"{effective_directions(G):.2f}")
    if kind == "basket":
        st.caption("Basket values here use the moment-matched lognormal approximation; research pricing errors use Monte Carlo.")
    l, r = st.columns(2)
    with l:
        g = np.linspace(0.5, 1.5, 81) * S[0]
        val, pay = [], []
        for x in g:
            s2 = S.copy()
            s2[0] = x
            val.append(price(c, Market(s2, 0.03), cov))
            pay.append({"call": x - K, "exchange": x - s2[-1], "spread": x - s2[-1] - K, "worst_of": s2.min() - K,
                        "basket": float(np.dot(w, s2)) - K if w else 0}[kind])
        f = go.Figure([go.Scatter(x=g, y=val, name="Value today", line_color=BLUE),
                       go.Scatter(x=g, y=np.maximum(pay, 0), name="Payoff at expiry", line=dict(color=GREY, dash="dash"))])
        show(layout(f, x="Price of asset 1", y="Value", title="Value and payoff"))
    with r:
        lab = [f"Asset {i + 1}" for i in range(n)]
        f = go.Figure(go.Heatmap(z=G, x=lab, y=lab, colorscale="RdBu", zmid=0, text=np.round(G, 2), texttemplate="%{text}"))
        show(layout(f.update_yaxes(autorange="reversed"), title="Sensitivity of value to covariance"))
    if n > 1:
        gr = np.linspace(-0.45 if n == 3 else -0.95, 0.98, 70)
        val = []
        for x in gr:
            Q = np.full((n, n), x)
            np.fill_diagonal(Q, 1)
            val.append(price(c, m, Q * np.outer(vol, vol)))
        show(layout(go.Figure(go.Scatter(x=gr, y=val, line_color=BLUE)), 300, "Correlation", "Value", "Value against correlation"))


def covlab():
    st.title("Covariance Laboratory")
    st.caption(ILLUSTRATIVE)
    with st.sidebar:
        reg = st.selectbox("Market structure", REGIMES, index=2, format_func=REG.get)
        n = st.select_slider("Assets", [10, 25, 50, 100], 50)
        T = st.select_slider("Days of history", [40, 63, 126, 252, 504], 126)
        names = ["lw_cc", "lw_identity", "nls", "rmt_clip", "factor_mp", "ds_book", "ewma", "dcc", "kalman_factor"]
        e = st.selectbox("Filtered estimator", names, index=3, format_func=LAB.get)
        seed = st.number_input("Seed", 0, 9999, 1)
    sim = simulate(reg, n, T, 63, np.random.default_rng(int(seed)))
    tau = 0.25
    book = [Contract("exchange", (0, 1), tau), Contract("exchange", (0, n - 1), tau),
            Contract("basket", tuple(range(n)), tau, 100.0, tuple(np.full(n, 1 / n)))]
    mkt = Market(np.full(n, 100.0), 0.03)
    w = Workspace(sim.returns[:T], book, mkt, 63)
    Sig = sim.average_cov(T, T + 63)
    est = estimate(e, w)
    Rs, Re, Rt = (static.corr_from_cov(x)[0] for x in (w.S, est.cov, Sig))
    for c, M, t in zip(st.columns(3), (Rs, Re, Rt), ("Sample correlation", LAB[e], "TRUE correlation (simulator only)")):
        with c:
            show(heat(M, t, 1.0))
    ev = np.linalg.eigvalsh(Rs)
    lo, hi = rmt.mp_edges(n, T)
    k = rmt.mp_factor_count(ev, T)
    l, r = st.columns(2)
    with l:
        x = np.linspace(max(lo, 1e-3), hi, 300)
        f = go.Figure([go.Histogram(x=ev, nbinsx=60, histnorm="probability density", name="Sample eigenvalues", marker_color=BLUE),
                       go.Scatter(x=x, y=rmt.mp_density(x, n, T), name="Marchenko-Pastur noise density", line_color=RED)])
        f.add_vline(x=hi, line_dash="dash", line_color=RED)
        show(layout(f, x="Eigenvalue", y="Density", title=f"{k} eigenvalue(s) above the noise edge at {hi:.2f}"))
        if n > T:
            st.caption(f"With more assets than days, about {n - T + 1} eigenvalues are exactly zero.")
        st.caption("The noise edge is an asymptotic guide. Eigenvalues inside it can still carry economic information.")
    with r:
        rows = []
        for nm in ["sample", *names]:
            q = est if nm == e else estimate(nm, w)
            ew = np.linalg.eigvalsh(q.cov)
            err = [abs(price_sensitivity(c, mkt, Sig * 252).dot(q.for_contract(i) - Sig)) * 252 for i, c in enumerate(book)]
            rows.append({"Estimator": LAB[nm], "Condition number": f"{ew[-1] / ew[0]:,.0f}" if ew[0] > 1e-10 * ew[-1] else "singular",
                         "Frobenius error": round(float(np.linalg.norm(q.cov - Sig) / np.linalg.norm(Sig)), 3),
                         "Exchange 1-2 error": round(float(err[0]), 3), f"Exchange 1-{n} error": round(float(err[1]), 3),
                         "Basket error": round(float(err[2]), 3)})
        st.markdown("**Errors on this one draw** (option errors are first-order, in price units)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=400)


def kalmanlab():
    st.title("Kalman Filter Laboratory")
    st.caption(ILLUSTRATIVE)
    with st.sidebar:
        days = st.slider("Days", 250, 2500, 1000, 50)
        phi = st.slider("Daily persistence of log variance", 0.90, 0.995, 0.98, 0.005)
        sd = st.slider("Size of volatility swings", 0.0, 1.2, 0.6, 0.05)
        m = st.select_slider("Days per observation", [1, 5, 10], 5)
        lam = st.slider("EWMA decay", 0.85, 0.995, 0.94, 0.005)
        seed = st.number_input("Seed", 0, 9999, 3)
    rng = np.random.default_rng(int(seed))
    h = np.zeros(days)
    h[0] = rng.normal(0, sd)
    for t in range(1, days):
        h[t] = phi * h[t - 1] + rng.normal(0, sd * np.sqrt(1 - phi**2))
    f = rng.standard_normal(days) * np.exp(h / 2) * 0.01
    y, rv = block_log_variance(f, m)
    p = fit_logvar_model(y, rv)
    o = logvar_filter(y, p)
    end = days - np.arange(len(y))[::-1] * m - 1
    ann = lambda x: 100 * np.sqrt(252 * np.exp(x))
    ew = np.empty(days)
    s = float(np.var(f[:20]))
    for t in range(days):
        s = lam * s + (1 - lam) * f[t] ** 2
        ew[t] = s
    band = 1.96 * np.sqrt(o["P"])
    fig = go.Figure([
        go.Scatter(x=end, y=ann(o["h"] + band), line_width=0, showlegend=False, hoverinfo="skip"),
        go.Scatter(x=end, y=ann(o["h"] - band), fill="tonexty", line_width=0, fillcolor="rgba(31,90,146,.18)", name="95% filter band"),
        go.Scatter(x=end, y=ann(y), mode="markers", marker=dict(size=4, color=GREY), name="Noisy observations"),
        go.Scatter(x=np.arange(days), y=ann(h) * 0.01, line_color="black", name="TRUE volatility"),
        go.Scatter(x=end, y=ann(o["h"]), line_color=BLUE, name="Kalman filtered"),
        go.Scatter(x=np.arange(days), y=100 * np.sqrt(252 * ew), line=dict(color=RED, width=1.2), name="EWMA")])
    k = np.arange(1, 26)
    d, stat = o["next_h"] - p["mu"], p["q"] / (1 - p["phi"] ** 2)
    mean, var = p["mu"] + p["phi"] ** (k - 1) * d, stat + p["phi"] ** (2 * (k - 1)) * (o["next_P"] - stat)
    fig.add_scatter(x=days - 1 + k * m, y=ann(mean + 0.5 * var), line=dict(color=GREEN, dash="dash"), name="Kalman forecast")
    top = float(np.quantile(np.r_[ann(y), ann(h) * 0.01], 0.995)) * 1.15
    fig.update_yaxes(range=[0, top])
    show(layout(fig, 460, "Day", "Annualised volatility, %"))
    tv = h[end] + 2 * np.log(0.01)
    c = st.columns(4)
    c[0].metric("Log-variance RMSE, Kalman", f"{np.sqrt(np.mean((o['h'] - tv) ** 2)):.3f}")
    c[1].metric("Log-variance RMSE, EWMA", f"{np.sqrt(np.mean((np.log(ew[end]) - tv) ** 2)):.3f}")
    c[2].metric("Estimated persistence per observation", f"{p['phi']:.2f}")
    c[3].metric("Known observation noise variance", f"{rv:.2f}")
    st.caption("Observation noise is log chi-square, treated as Gaussian. This is a quasi-likelihood approximation that improves "
               "with more days per observation. Forecast variance includes the half-variance retransformation term. This example "
               "has a long history; the research windows hold only 25 to 100 five-day observations.")


def comparison():
    st.title("Model Comparison")
    r = need_results()
    a = table(r, "all_estimators.csv")
    b = st.radio("Benchmark", list(a.b.unique()), format_func=LAB.get, horizontal=True)
    t = a[a.b == b].sort_values("pct")
    if st.checkbox("Hide the diagonal estimator (very large error)", True):
        t = t[t.a != "diagonal"]
    cm = {"ORACLE": GREY, "derivative": RED, "conventional": BLUE}
    show(forest(t.label, t, [cm.get(g, GREEN) for g in t.group]))
    st.caption("Sealed test, core cells, 95% paired bootstrap intervals. Red: derivative-specific. Blue: conventional. Green: RMT, "
               "dynamic, ablation and control. Grey: ORACLE, which uses the true covariance and is not achievable.")
    s = table(r, "pricing_summary.csv")
    st.subheader("Pricing errors")
    c = st.columns(3)
    stage = c[0].selectbox("Design stage", list(s.stage.unique()))
    s = s[s.stage == stage]
    reg = c[1].selectbox("Regime", list(s.regime.unique()), format_func=REG.get)
    fam = c[2].selectbox("Payoff", list(s.family.unique()), format_func=NICE.get)
    q = s[(s.regime == reg) & (s.family == fam)].assign(Estimator=lambda d: d.estimator.map(LAB))
    st.dataframe(q[["Estimator", "n", "T", "H", "m", "rmse", "mae", "bias", "var_bias", "lambda_mean", "replicates"]].sort_values(
        ["n", "T", "H", "m", "rmse"]).rename(columns={"n": "Assets", "T": "Window", "H": "Days to expiry", "m": "Moneyness", "rmse":
                                                       "RMSE", "mae": "Mean abs. error", "bias": "Bias", "var_bias": "Variance bias",
                                                       "lambda_mean": "Mean intensity", "replicates": "Simulations"}),
        hide_index=True, width="stretch", height=330)
    l, rr = st.columns(2)
    with l:
        st.subheader("Covariance losses")
        m = table(r, "covariance_losses.csv")
        m = m[(m.stage == stage) & (m.regime == reg)].assign(Estimator=lambda d: d.estimator.map(LAB))
        st.dataframe(m[["Estimator", "n", "T", "frobenius", "stein", "condition_median"]].sort_values(["n", "T", "frobenius"]),
                     hide_index=True, width="stretch", height=330)
    with rr:
        st.subheader("Computing time")
        f = ROOT / "results" / "metadata" / "profiling.json"
        if f.exists():
            d = pd.DataFrame(json.loads(f.read_text())["estimator_seconds"]).T * 1000
            d.index = [LAB.get(i, i) for i in d.index]
            st.dataframe(d.round(1).rename(columns=lambda x: f"N={x} (ms)"), width="stretch", height=330)
    st.subheader("Ablation")
    ab = table(r, "ablation.csv")
    ms = {"pricing": "Pricing, all regimes", "pricing_static": "Pricing, static", "pricing_dynamic": "Pricing, dynamic", "hedging": "Hedging"}
    k = st.radio("Scope", [x for x in ms if x in set(ab.metric)], format_func=ms.get, horizontal=True)
    g = ab[ab.metric == k]
    show(forest(g.components, g, x="RMSE vs the same model with no components, %"))


def hedginglab():
    st.title("Hedging Laboratory")
    r = need_results()
    st.caption("Short option, delta hedged on simulated paths. All estimators share path, premium and contract. P&L measures hedging "
               "error, not trading profit.")
    p, s = table(r, "hedging_paths.parquet"), table(r, "hedging_summary.csv")
    c = st.columns(3)
    reg = c[0].selectbox("Regime", list(p.regime.unique()), format_func=REG.get)
    fam = c[1].selectbox("Payoff", list(p.family.unique()), format_func=NICE.get)
    bps = c[2].select_slider("Transaction cost (basis points)", sorted(s.cost_bps.unique()), 0.0)
    q = p[(p.regime == reg) & (p.family == fam)]
    f = go.Figure()
    for e, col in zip(q.estimator.unique(), (BLUE, RED, GREEN, "#7a5ba6", GREY)):
        x = q[q.estimator == e]
        f.add_trace(go.Violin(y=x.pnl0 - bps * 1e-4 * x.fv_turnover, name=LAB[e], line_color=col, box_visible=True, points=False))
    f.update_layout(showlegend=False)
    show(layout(f, 420, y="Terminal hedging P&L", title="Distribution across simulated paths, daily rebalancing"))
    rb = st.radio("Rebalancing", [1, 5], format_func={1: "Daily", 5: "Every 5 days"}.get, horizontal=True)
    t = s[(s.regime == reg) & (s.family == fam) & (s.cost_bps == bps) & (s.rebalance == rb)].sort_values("rmse")
    st.dataframe(pd.DataFrame({"Estimator": t.estimator.map(LAB), "Mean P&L": t.mean_pnl, "Std. dev.": t.sd_pnl, "RMSE": t.rmse,
                               "Expected shortfall 95%": t.expected_shortfall_95, "Turnover": t.turnover, "Mean cost": t.mean_cost}).round(3),
                 hide_index=True, width="stretch")
    st.subheader("Paired comparison of hedging error")
    h = table(r, "hedging_comparisons.csv")
    x = h[(h.scope == "all") & (h.b == "lw_cc") & (h.cost_bps == bps) & (h.rebalance == rb)].sort_values("pct")
    show(forest(x.a.map(LAB), x, [GREY if "oracle" in e else BLUE for e in x.a], x="Hedging RMSE vs Ledoit-Wolf, %"))
    st.caption("The grey ORACLE point hedges with the true covariance: it bounds what better covariance estimation could achieve.")
    l, rr = st.columns(2)
    with l:
        st.subheader("By regime")
        ds = meta(r, "analysis.json")["derivative_specific"]
        y = h[(h.scope != "all") & (h.a == ds) & (h.b == "lw_cc") & (h.cost_bps == bps) & (h.rebalance == rb)]
        show(forest([REG[k] for k in y.scope], y, x="Hedging RMSE, derivative-specific vs Ledoit-Wolf, %"))
    with rr:
        st.subheader("Tail loss at this cost")
        z = q.assign(pnl=q.pnl0 - bps * 1e-4 * q.fv_turnover).groupby("estimator").pnl.apply(expected_shortfall)
        show(layout(go.Figure(go.Bar(x=[LAB[k] for k in z.index], y=z.values, marker_color=BLUE)), 330, y="Expected shortfall 95%"))
    hist = Paths("historical", ROOT).tables / "comparisons.csv"
    if hist.exists():
        st.subheader("Real equity returns, synthetic contracts")
        d = pd.read_csv(hist)
        k = st.radio("Outcome", ["hedging", "pricing"], horizontal=True,
                     format_func={"hedging": "Hedging P&L RMSE", "pricing": "Forecast error in option-price units"}.get)
        g = d[(d.metric == k) & (d.cost_bps == 0)]
        show(forest([f"{LAB[a]} vs {LAB[b]}" for a, b in zip(g.a, g.b)], g))
        st.caption("Walk-forward test period, block-bootstrap intervals. Contracts are synthetic and no market option prices were used. "
                   "The ticker list was chosen with hindsight, so survivorship bias applies.")


def phase2():
    from covariancelab.phase2 import theory as th
    from covariancelab.phase2.estimators import CANDIDATES, LABELS as L2
    from covariancelab.phase2.simulate import VOLS
    st.title("Phase II: Highly Correlated Pairs")
    st.markdown("**Does covariance shrinkage misprice options on near-duplicate assets, and is a targeted estimator better than "
                "estimating the spread variance directly?** This extension is separate from the version 1 study.")
    st.subheader("Correlation sensitivity explorer")
    st.caption(ILLUSTRATIVE.replace("with simulated inputs", "from closed-form formulas"))
    c = st.columns(6)
    s1 = c[0].slider("Volatility 1", 0.10, 0.60, 0.25, 0.01)
    s2 = c[1].slider("Volatility 2", 0.10, 0.60, 0.25, 0.01)
    rho = c[2].select_slider("True correlation", [0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999], 0.98)
    rb = c[3].slider("Target correlation", 0.0, 0.9, 0.35, 0.05)
    lam = c[4].slider("Shrinkage intensity", 0.0, 1.0, 0.20, 0.01)
    tau = c[5].slider("Maturity in years", 0.05, 1.0, 0.25, 0.05)
    v = float(th.spread_variance(s1, s2, rho))
    vs = float(th.spread_variance(s1, s2, (1 - lam) * rho + lam * rb))
    pr = lambda x: float(th.price_derivatives(100.0, 100.0, x, tau)[0]) * 100
    m = st.columns(4)
    m[0].metric("Spread volatility, true / shrunk", f"{100 * v**.5:.1f}% / {100 * vs**.5:.1f}%")
    m[1].metric("Variance error", f"{100 * (vs / v - 1):+.0f}%")
    m[2].metric("Price error, bp of spot", f"{pr(vs) - pr(v):+.1f}")
    m[3].metric("Price error, % of price", f"{100 * (pr(vs) / pr(v) - 1):+.0f}%")
    g = 1 - np.geomspace(0.5, 0.0005, 120)
    vg, sg = th.spread_variance(s1, s2, g), th.spread_variance(s1, s2, (1 - lam) * g + lam * rb)
    ab = np.array([pr(b) - pr(a) for a, b in zip(vg, sg)])
    rel = 100 * ab / np.array([pr(a) for a in vg])
    for col, y, ttl in zip(st.columns(2), (ab, rel), ("Price error, bp of spot (bounded)", "Price error, % of price (diverges if volatilities are equal)")):
        f = go.Figure(go.Scatter(x=1 - g, y=y, line_color=RED, customdata=g, hovertemplate="correlation %{customdata:.4f}: %{y:.1f}<extra></extra>"))
        f.update_xaxes(type="log", autorange="reversed", tickvals=[0.5, 0.1, 0.05, 0.01, 0.001], ticktext=["0.5", "0.9", "0.95", "0.99", "0.999"])
        with col:
            show(layout(f, 300, "True correlation", title=ttl))
    st.caption(f"Without shrinkage, {252} days of independent Gaussian returns give a variance estimate with about "
               f"{100 * th.sample_relative_variance(252) ** .5:.0f}% sampling error at every correlation level.")

    run = next(((n, t) for n in ("phase2_research", "phase2_quick") for t in ("confirmation", "validation", "development")
                if (Paths(n, ROOT).tables / t / "pricing_cells.parquet").exists()), None)
    if run is None:
        st.warning("No Phase II results found. Run: python -m covariancelab phase2 run --config configs/phase2_quick.yaml")
        return
    name, tag = run
    if tag == "confirmation":
        h = meta(name, "hypotheses_confirmation.json")
        st.success(f"Confirmation data. Verdict: {h.get('verdict', 'see the report')}")
    else:
        st.warning(f"The results below use {tag} data. They are NOT confirmatory: the confirmation data have not been opened.")
    if name == "phase2_quick":
        st.info("Small demonstration run, too noisy for conclusions.")
    sel = meta(name, f"analysis_{tag}.json")["selection_used"]
    cells_ = table(name, f"{tag}/pricing_cells.parquet")
    core = cells_[cells_.stage == "core"]
    st.subheader("Shrinkage-induced bias and pricing error")
    k = st.columns(4)
    pick = lambda col, lab, vals, fmt=str: k[col].selectbox(lab, ["All", *vals], format_func=lambda x: "All" if x == "All" else fmt(x))
    stc, reg = pick(0, "Market structure", sorted(core.structure.unique())), pick(1, "Regime (Phase II)", sorted(core.regime.unique()))
    vr = pick(2, "Volatilities", sorted(core.vr.unique()), lambda x: "{:.0%} and {:.0%}".format(*VOLS[x]))
    mny = k[3].selectbox("Moneyness", ["atm", "0.95", "1.05", "z-1", "z+1"], format_func={"atm": "At the money", "0.95": "0.95", "1.05": "1.05",
                         "z-1": "One std. dev. out", "z+1": "One std. dev. in"}.get)
    q = core[(core.moneyness == mny) & (core.reading == "native")]
    for col, val in (("structure", stc), ("regime", reg), ("vr", vr)):
        q = q if val == "All" else q[q[col] == val]
    ew = f"{sel['ewma_lambda']:g}"
    who = st.multiselect("Estimators", list(L2)[:-1], ["lw_cc", "lw_identity", "nls", "dcc", "direct_sample", "direct_garch", sel["candidate"]],
                         format_func=L2.get)
    out = st.radio("Measure", ["rmse_bp", "rel_rmse", "vol_pts_rmse", "var_bias_rel"], horizontal=True, format_func={
        "rmse_bp": "RMSE, bp of spot", "rel_rmse": "RMSE, share of price", "vol_pts_rmse": "RMSE, volatility points", "var_bias_rel": "Variance bias, relative"}.get)
    f = go.Figure()
    for e in who:
        y = q[q.estimator == e].groupby("rho")[out].mean()
        f.add_scatter(x=1 - y.index, y=y, name=L2[e], customdata=y.index, hovertemplate="correlation %{customdata}: %{y:.3g}")
    rr = np.sort(core.rho.unique())
    f.update_xaxes(type="log", autorange="reversed", tickvals=1 - rr, ticktext=[f"{x:g}" for x in rr])
    if out != "var_bias_rel":
        f.update_yaxes(type="log")
    show(layout(f, 420, "Correlation of the pair"))
    if q.percent_unreliable.any() and out in ("rel_rmse", "vol_pts_rmse"):
        st.caption("Cells with less than 1 bp of time value are left out: percentages mean nothing there.")
    l, r = st.columns(2)
    with l:
        st.subheader("Against direct variance estimation")
        p = table(name, f"{tag}/pricing_comparisons.csv")
        p = p[(p.scope == "core, rho>=0.90") & (p.moneyness == "atm") & (p.reading == "native") & (p.b == sel["strongest_direct"])].sort_values("pct")
        hide = p.pct > 1
        same = p.same_as.map(lambda s: f" [= {L2[s]}]" if isinstance(s, str) and s else "")
        show(forest((p.label + same)[~hide], p[~hide], [RED if a in CANDIDATES else BLUE for a in p.a[~hide]],
                    x=f"Price RMSE vs {L2[sel['strongest_direct']]}, %"))
        st.caption("Correlation 0.90 and above. Red: new candidates. Bracketed pairs are algebraically identical, so they count once. "
                   "Not shown, error more than doubled: " + (", ".join(f"{a} ({pct(x)})" for a, x in zip(p.label[hide], p.pct[hide])) or "none") + ".")
    with r:
        st.subheader("Bias-variance decomposition")
        d = table(name, f"{tag}/decomposition.csv")
        e = st.selectbox("Estimator", list(dict.fromkeys(d.estimator)), index=list(dict.fromkeys(d.estimator)).index("lw_cc"), format_func=L2.get)
        y = d[(d.stage == "core") & (d.estimator == e)].groupby("rho")[["variance", "bias2"]].mean()
        xs = [f"{x:g}" for x in y.index]
        show(layout(go.Figure([go.Bar(x=xs, y=y.variance, name="Variance", marker_color="#9db8d2"),
                               go.Bar(x=xs, y=y.bias2, name="Squared bias", marker_color=RED)]).update_layout(barmode="stack"), 400,
                    "Correlation of the pair", "Mean squared price error, bp squared"))
    st.subheader("Hedging")
    h = table(name, f"{tag}/hedging_comparisons.csv")
    cst = st.select_slider("Cost (basis points)", sorted(h.cost_bps.unique()), 0.0)
    y = h[(h.scope == "rho>=0.90") & (h.rebalance == 1) & (h.cost_bps == cst) & (h.b == sel["strongest_direct"])].sort_values("pct")
    y = y[y.pct < 1]
    show(forest(y.a.map(L2), y, x=f"Hedging RMSE vs {L2[sel['strongest_direct']]}, %"))
    st.caption("Daily hedging of a synthetic option on simulated paths. Hedging error, not trading profit.")
    f = ROOT / "reports" / "phase2" / "protocol.md"
    if f.exists():
        with st.expander("Pre-registered confirmation protocol"):
            st.markdown(f.read_text(encoding="utf-8"))


def methodology():
    st.title("Research Methodology")
    doc("methodology.md")


def limitations():
    st.title("Limitations")
    doc("limitations.md")


def phase3():
    st.title("Phase III: Exposure-aware estimation")
    st.write("Phase III asks whether estimator choice should depend on the book's exposure. "
             "Phase I and Phase II results are unchanged and are not confirmation data for this page.")
    root = ROOT / "results" / "phase3"
    summary = root / "phase3_development" / "development_summary.json"
    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        st.warning("Development results. These are not confirmatory.")
        st.json({k: s[k] for k in ("strongest_fixed", "oracle_improvement", "gate0_continue_selection",
                                   "development_tpr", "development_fpr", "diagnostic_meets_target")})
        st.dataframe(pd.Series(s["mean_loss"], name="development primary loss"))
    else:
        st.info("No Phase III development results are on disk yet.")
    conf = root / "phase3_confirmation" / "confirmation_summary.json"
    if conf.exists():
        st.success("Confirmation results loaded from file.")
        st.json(json.loads(conf.read_text(encoding="utf-8")))
    st.caption("Interactive distortion example below uses simulated inputs and is not a research result.")
    rho = st.slider("Pair correlation", 0.0, 0.99, 0.9, key="p3rho")
    shrink = st.slider("Shrink correlation toward 0.3", 0.0, 1.0, 0.2, key="p3sh")
    vol = 0.2
    true_v = 2 * vol**2 * (1 - rho)
    shrunk = 0.3 + shrink * (rho - 0.3)
    cand_v = 2 * vol**2 * (1 - shrunk)
    st.write({"true_spread_variance": true_v, "shrunk_spread_variance": cand_v,
              "relative_distortion": cand_v / true_v - 1 if true_v > 1e-10 else None})


PAGES = {"Overview": overview, "Derivative Explorer": explorer, "Covariance Laboratory": covlab,
         "Kalman Filter Laboratory": kalmanlab, "Model Comparison": comparison, "Hedging Laboratory": hedginglab,
         "Research Methodology": methodology, "Limitations": limitations, "Phase II: Correlated Pairs": phase2,
         "Phase III: Exposure": phase3}
with st.sidebar:
    st.markdown("### CovarianceLab")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed", key="page")
    st.divider()
PAGES[page]()
