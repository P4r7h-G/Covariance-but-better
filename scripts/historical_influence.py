"""How much do a few start dates drive the historical comparison? Exploratory; reads the saved walk-forward file."""
import json

import numpy as np
import pandas as pd

from covariancelab.config import Paths, now, write_json
from covariancelab.evaluation.inference import block_log_ratio


def main():
    P = Paths("historical")
    d = pd.read_parquet(P.raw / "walk_forward.parquet")
    prot = json.loads((P.meta / "protocol.json").read_text())
    ds, conv = prot["derivative_specific"], prot["strongest_conventional"]
    d = d[d.period == "test"].assign(price=lambda x: x.price_error**2, hedge=lambda x: x.pnl_1**2)
    # option lives that overlap the 2020 crash window start between these dates
    crash = (d.date >= "2020-01-01") & (d.date <= "2020-06-30")
    rows, share = [], {}
    for m in ("price", "hedge"):
        by = d[d.estimator == "lw_cc"].groupby("date")[m].mean().sort_values(ascending=False)
        share[m] = {"top_5_dates_share_of_squared_error": float(by.iloc[:5].sum() / by.sum()),
                    "top_5_dates": [str(x.date()) for x in by.index[:5]]}
        for a, b in dict.fromkeys([(ds, "lw_cc"), (ds, conv), ("abl_111", "lw_cc"), ("abl_111", conv), ("sample", "lw_cc")]):
            for scope, g in (("all test dates", d), ("without starts Jan-Jun 2020", d[~crash])):
                p = {e: g[g.estimator == e].groupby(["date", "family"])[m].mean().unstack() for e in (a, b)}
                r = block_log_ratio(p[a].to_numpy(), p[b].to_numpy(), prot["block_dates"], 5000)
                rows.append({"metric": m, "a": a, "b": b, "scope": scope, **r})
    t = pd.DataFrame(rows)
    t.to_csv(P.tables / "influence.csv", index=False)
    write_json(P.meta / "influence.json", {"recorded_utc": now(), "status": "exploratory, run after the test results were seen", **share})
    print(json.dumps(share, indent=1))
    print(t[["metric", "a", "b", "scope", "dates", "pct", "pct_lo", "pct_hi", "p_improve"]].round(4).to_string())


if __name__ == "__main__":
    main()
