"""Stage-4 gate: does simple derivative-specific shrinkage add value on DEVELOPMENT (train) simulations?

Runs the core cells of the research grid on the train split with conventional and derivative-specific
estimators only, and records the finding before RMT/Kalman/ablation work is evaluated.
Usage: python scripts/development_gate.py [config]
"""
import sys

import pandas as pd

from covariancelab.config import Paths, cells, find_root, load_config, now, write_json
from covariancelab.evaluation.inference import paired_bootstrap
from covariancelab.experiments.runner import load, run_split

FAMS = ["exchange_within", "exchange_across", "spread", "basket_equal", "basket_concentrated"]
EST = ["sample", "diagonal", "lw_identity", "lw_cc", "frob_jack", "nls", "ds_price", "ds_price_cv", "ds_hedge",
       "ds_combined", "ds_book"]


def main():
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else find_root() / "configs" / "research.yaml")
    P = Paths(cfg["name"]).make()
    only = [c for c in cells(cfg) if c.stage == "core"]
    run_split(cfg, "train", EST, [], {}, P, only=only, tag="gate_train")
    df = load(P, "gate_train", "pricing")
    kw = {"draws": 2000, "margin": cfg["analysis"]["margin"]}
    rows = []
    for e in [x for x in EST if x != "lw_cc"] + ["oracle_lambda_price", "oracle_lambda_frob"]:
        d = df[df.regime.isin(df[df.estimator == "oracle_lambda_price"].regime.unique())] if "oracle" in e else df
        rows.append({"family": "ALL", **paired_bootstrap(d, e, "lw_cc", FAMS, **kw)})
        for f in FAMS:
            rows.append({"family": f, **paired_bootstrap(d, e, "lw_cc", [f], **kw)})
    t = pd.DataFrame(rows)
    t.to_csv(P.tables / "gate_development.csv", index=False)
    by = [{"regime": r, "n": n, **paired_bootstrap(g, "ds_price", "lw_cc", FAMS, **kw)}
          for (r, n), g in df.groupby(["regime", "n"])]
    pd.DataFrame(by).to_csv(P.tables / "gate_development_by_cell.csv", index=False)
    b = t[(t.family == "ALL")].set_index("a")
    write_json(P.meta / "gate_development.json", {
        "recorded_utc": now(), "data": "train split only", "benchmark": "lw_cc",
        "effect_unit": "percent change in pooled pricing RMSE (negative = better than lw_cc)",
        "pooled": {k: [round(100 * float(b.loc[k, c]), 2) for c in ("pct", "pct_lo", "pct_hi")] for k in b.index}})
    print(t[t.family == "ALL"][["a", "pct", "pct_lo", "pct_hi", "p_two_sided"]].to_string(float_format="%.4f"))
    print(t.pivot(index="a", columns="family", values="pct").round(3).to_string())
    print(pd.DataFrame(by).pivot(index="regime", columns="n", values="pct").round(3).to_string())


if __name__ == "__main__":
    main()
