"""Audit check 2: version 1 closed-form prices and Greeks against QuantLib and 22-digit integration.

    python scripts/audit_pricing.py export            # project environment: writes project values
    <throwaway venv>/python scripts/audit_pricing.py check   # QuantLib + mpmath, no project import

References: QuantLib BlackCalculator and AnalyticEuropeanMargrabeEngine; mpmath quadrature of the
payoff against the lognormal density. Correlation sensitivities use mpmath differentiation.
"""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tables/phase2_audit"
TMP = OUT / "pricing_project_values.json"
R, Q1, Q2 = 0.03, 0.01, 0.025


def cases():
    bs = [dict(S=100.0, K=k, vol=v, days=d) for k, v, d in itertools.product((40.0, 80.0, 100.0, 125.0, 250.0), (0.1, 0.27, 0.6), (1, 21, 91, 365))]
    pairs = [(0.2, 0.2), (0.27, 0.25), (0.15, 0.45), (0.5, 0.2)]
    ex = [dict(S1=100.0, S2=s2, v1=a, v2=b, rho=rho, days=d) for s2, (a, b), rho, d in
          itertools.product((70.0, 100.0, 105.0, 140.0), pairs, (-0.5, 0.0, 0.5, 0.92, 0.99, 0.999), (1, 91, 365))]
    sp = [dict(S1=100.0, S2=s2, K=5.0, v1=a, v2=b, rho=rho, days=d) for s2, (a, b), rho, d in
          itertools.product((85.0, 95.0, 100.0), pairs, (0.0, 0.65, 0.92, 0.99, 0.999), (1, 5, 21, 91))]
    return bs, ex, sp


def export():
    import numpy as np
    from covariancelab.derivatives import analytic as an
    bs, ex, sp = cases()
    for c in bs:
        T, v = c["days"] / 365, c["vol"] ** 2
        c.update(price=float(an.bs_call(c["S"], c["K"], v, T, R, Q1)), put=float(an.bs_put(c["S"], c["K"], v, T, R, Q1)),
                 delta=float(an.bs_delta(c["S"], c["K"], v, T, R, Q1)), vega=float(an.bs_dvar(c["S"], c["K"], v, T, R, Q1)) * 2 * c["vol"])
    for c in ex:
        T, s = c["days"] / 365, an.exchange_variance(c["v1"]**2, c["v2"]**2, c["rho"] * c["v1"] * c["v2"])
        d1, d2 = an.margrabe_deltas(c["S1"], c["S2"], s, T, Q1, Q2)
        dv = float(an.margrabe_dvar(c["S1"], c["S2"], s, T, Q1, Q2))
        c.update(price=float(an.margrabe(c["S1"], c["S2"], s, T, Q1, Q2)), delta1=float(d1), delta2=float(d2),
                 drho=-2 * c["v1"] * c["v2"] * dv, vega1=dv * (2 * c["v1"] - 2 * c["rho"] * c["v2"]))
    for c in sp:
        T = c["days"] / 365
        p, d1, d2 = an.spread_call(c["S1"], c["S2"], c["K"], c["v1"]**2, c["v2"]**2, c["rho"] * c["v1"] * c["v2"], T, R, Q1, Q2, with_delta=True)
        c.update(price=float(p), delta1=float(d1), delta2=float(d2))
    TMP.write_text(json.dumps({"bs": bs, "exchange": ex, "spread": sp}, indent=1))
    print("exported", len(bs), len(ex), len(sp))


def check():
    import mpmath as mp
    import pandas as pd
    import QuantLib as ql
    mp.mp.dps = 22
    d = json.loads(TMP.read_text())
    N = mp.ncdf
    n = mp.npdf
    m = mp.mpf

    def black(F, K, w):
        if w <= 0:
            return max(F - K, m(0))
        s = mp.sqrt(w)
        d1 = mp.log(F / K) / s + s / 2
        return F * N(d1) - K * N(d1 - s)

    def integral(f, kinks):
        pts = sorted({m(-14), m(14), *[k for k in kinks if -14 < k < 14], *[m(x) for x in (-6, -3, 0, 3, 6)]})
        return mp.quad(lambda z: f(z) * n(z), pts)

    rows = []
    add = lambda kind, c, q, got, ref, src: rows.append({"kind": kind, **{k: c.get(k) for k in ("S", "K", "vol", "S1", "S2", "v1", "v2", "rho", "days")},
                                                        "quantity": q, "project": got, "reference": float(ref), "source": src,
                                                        "abs_diff": abs(got - float(ref))})
    today = ql.Date(1, 6, 2026)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    flat = lambda r: ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    vol = lambda v: ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), v, dc))

    for c in d["bs"]:
        T, s = m(c["days"]) / 365, m(c["vol"]) * mp.sqrt(m(c["days"]) / 365)
        F, D, K = m(c["S"]) * mp.exp((m(R) - m(Q1)) * T), mp.exp(-m(R) * T), m(c["K"])
        ref = D * integral(lambda z: max(F * mp.exp(s * z - s * s / 2) - K, 0), [mp.log(K / F) / s + s / 2])
        add("call", c, "price", c["price"], ref, "mpmath payoff integral")
        add("call", c, "put", c["put"], ref - D * (F - K), "mpmath + put-call parity")
        b = ql.BlackCalculator(ql.PlainVanillaPayoff(ql.Option.Call, c["K"]), float(F), float(s), float(D))
        add("call", c, "price", c["price"], b.value(), "QuantLib")
        add("call", c, "delta", c["delta"], b.delta(c["S"]), "QuantLib")
        add("call", c, "vega", c["vega"], b.vega(float(T)), "QuantLib")

    def ex_price(c, T, rho, S1=None, S2=None):
        """Condition on the S2 shock, integrate the Black price over it: does not use the spread-variance reduction."""
        v1, v2 = m(c["v1"]), m(c["v2"])
        S1, S2 = m(c["S1"]) if S1 is None else S1, m(c["S2"]) if S2 is None else S2
        rT = mp.sqrt(T)
        cond = v1**2 * (1 - rho**2) * T
        beta = rho * v1 * rT
        f = lambda z: black(S1 * mp.exp(-m(Q1) * T + beta * z - beta**2 / 2), S2 * mp.exp(-m(Q2) * T + v2 * rT * z - v2**2 * T / 2), cond)
        sl = beta - v2 * rT
        k = [(mp.log(S2 / S1) + (m(Q1) - m(Q2)) * T + (beta**2 - v2**2 * T) / 2) / sl] if abs(sl) > 1e-12 else []
        return integral(f, k)

    for c in d["exchange"]:
        T, rho = m(c["days"]) / 365, m(c["rho"])
        add("exchange", c, "price", c["price"], ex_price(c, T, rho), "mpmath conditional integral")
        h = m("1e-6")
        dr = (ex_price(c, T, rho + h) - ex_price(c, T, rho - h)) / (2 * h)
        add("exchange", c, "drho", c["drho"], dr, "mpmath central difference")
        ex = ql.EuropeanExercise(today + c["days"])
        p1 = ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(c["S1"])), flat(Q1), flat(R), vol(c["v1"]))
        p2 = ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(c["S2"])), flat(Q2), flat(R), vol(c["v2"]))
        o = ql.MargrabeOption(1, 1, ex)
        o.setPricingEngine(ql.AnalyticEuropeanMargrabeEngine(p1, p2, c["rho"]))
        add("exchange", c, "price", c["price"], o.NPV(), "QuantLib")
        add("exchange", c, "delta1", c["delta1"], o.delta1(), "QuantLib")
        add("exchange", c, "delta2", c["delta2"], o.delta2(), "QuantLib")

    for c in d["spread"]:
        T, rho, K = m(c["days"]) / 365, m(c["rho"]), m(c["K"])
        v1, v2, rT = m(c["v1"]), m(c["v2"]), mp.sqrt(T)
        cond, beta, D = v1**2 * (1 - rho**2) * T, rho * v1 * rT, mp.exp(-m(R) * T)
        F1 = lambda z: m(c["S1"]) * mp.exp((m(R) - m(Q1)) * T + beta * z - beta**2 / 2)
        X = lambda z: m(c["S2"]) * mp.exp((m(R) - m(Q2)) * T + v2 * rT * z - v2**2 * T / 2)
        g = lambda z: mp.log(F1(z) / (X(z) + K))
        grid = [m(i) / 2 for i in range(-28, 29)]
        kinks = [mp.findroot(g, (a, b), solver="anderson") for a, b in zip(grid, grid[1:]) if g(a) * g(b) < 0]
        w = 6 * mp.sqrt(cond) / max(abs(beta - v2 * rT), m("1e-3"))
        kinks = [x for k in kinks for x in (k - w, k, k + w)]
        s = mp.sqrt(cond)
        d1 = lambda z: g(z) / s + s / 2
        add("spread", c, "price", c["price"], D * integral(lambda z: black(F1(z), X(z) + K, cond), kinks), "mpmath conditional integral")
        add("spread", c, "delta1", c["delta1"], D * integral(lambda z: F1(z) * N(d1(z)), kinks) / m(c["S1"]), "mpmath conditional integral")
        add("spread", c, "delta2", c["delta2"], -D * integral(lambda z: X(z) * N(d1(z) - s), kinks) / m(c["S2"]), "mpmath conditional integral")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pricing_checks.csv", index=False)
    s = df.groupby(["kind", "quantity", "source"]).abs_diff.agg(["count", "max", "median"])
    print(s.to_string())
    print("\nworst cases\n", df.sort_values("abs_diff", ascending=False).head(12).drop(columns=["S", "vol"]).to_string())
    print("\nspread by rho/days, max price error\n", df[(df.kind == "spread")].pivot_table(index=["quantity", "rho"], columns="days", values="abs_diff", aggfunc="max").to_string())


if __name__ == "__main__":
    {"export": export, "check": check}[sys.argv[1]]()
