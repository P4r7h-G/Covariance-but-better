"""Audit check 3: compare version 1 hedging effects with and without accurate basket deltas (same replicates)."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from pathlib import Path
import audit_inference as ai
OUT = Path("results/tables/phase2_audit"); x = pd.read_parquet(OUT/"basket_rehedge.parquet")
B, rng = 10000, np.random.default_rng(9)
h = ai.load("hedging"); h = h[(h.rebalance == 1) & (h.rep < 30) & h.estimator.isin(["lw_cc","dcc","ds_combined","oracle_cov"])]
h = h.merge(x[["regime","n","rep","estimator","family","pnl_exact"]], how="left", on=["regime","n","rep","estimator","family"])
h["v1"] = h.pnl0**2; h["exact"] = np.where(h.family.str.startswith("basket"), h.pnl_exact, h.pnl0)**2
assert h.exact.notna().all()
print("premium: max |Levy-MC| / mean premium", (x.premium-x.premium_exact).abs().max(), x.premium_exact.mean())
print("P&L change sd", (x.pnl0-x.pnl_exact).std(), "P&L sd", x.pnl0.std(), "corr", np.corrcoef(x.pnl0, x.pnl_exact)[0,1])
c1, c2 = ai.cube(h, "v1"), ai.cube(h, "exact"); rows = []
for scope, fam in (("baskets only", [3,4]), ("all five families", range(5))):
    for b in ("lw_cc","dcc","oracle_cov"):
        A1,D1,A2,D2 = (c[e][:,:,list(fam)] for c,e in ((c1,"ds_combined"),(c1,b),(c2,"ds_combined"),(c2,b)))
        n = A1.shape[1]; s1=s2=0; e1=e2=0; K=A1.shape[0]*A1.shape[2]
        for c in range(A1.shape[0]):
            W = rng.multinomial(n, np.full(n,1/n), B)/n
            s1 = s1 + .5*np.log((W@A1[c])/(W@D1[c])).sum(1)/K; s2 = s2 + .5*np.log((W@A2[c])/(W@D2[c])).sum(1)/K
            e1 += .5*np.log(A1[c].mean(0)/D1[c].mean(0)).sum()/K; e2 += .5*np.log(A2[c].mean(0)/D2[c].mean(0)).sum()/K
        q = lambda s: tuple(100*np.expm1(np.quantile(s,[.025,.975])))
        rows.append({"scope":scope,"a":"ds_combined","b":b,"levy_pct":100*np.expm1(e1),"levy_lo":q(s1)[0],"levy_hi":q(s1)[1],"accurate_pct":100*np.expm1(e2),"accurate_lo":q(s2)[0],"accurate_hi":q(s2)[1],"change_points":100*(e2-e1),"change_lo":100*np.quantile(s2-s1,.025),"change_hi":100*np.quantile(s2-s1,.975),"replicates_per_cell":n})
r = pd.DataFrame(rows); r.to_csv(OUT/"basket_rehedge_summary.csv", index=False); pd.set_option("display.width",250,"display.max_columns",30); print(r.round(3).to_string())
