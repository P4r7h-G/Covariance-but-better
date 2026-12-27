"""How different are tightly linked pairs from each other? Sets ``peer_dispersion`` in the Phase II simulations.

Uses only version 1's DEVELOPMENT period (to 2015-12-31) of the cached equity prices. For each year it finds
same-sector pairs that are each other's most correlated partner and measures the spread of
log(v / (s1 s2)) across them, net of sampling noise.
"""
import json

import numpy as np
import pandas as pd
import yaml

from covariancelab.config import find_root, now, write_json
from covariancelab.data.historical import clean_prices

END = "2015-12-31"


def main():
    root = find_root()
    f = root / "data" / "raw" / "adjusted_close.parquet"
    if not f.exists():
        raise SystemExit("cached prices are not available; the calibrated value in configs/phase2_*.yaml stays as recorded")
    px = pd.read_parquet(f).loc[:END]
    px, _ = clean_prices(px)
    uni = yaml.safe_load((root / "configs" / "historical.yaml").read_text())["universe"]
    sector = {t: s for s, ts in uni.items() for t in ts}
    r = np.log(px).diff().dropna()
    rows = []
    for year, x in r.groupby(r.index.year):
        if len(x) < 200:
            continue
        R = x.corr().to_numpy()
        same = np.array([[sector[a] == sector[b] for b in x] for a in x])
        Q = np.where(same, R, -2.0)
        np.fill_diagonal(Q, -2.0)
        nn = Q.argmax(1)
        s = x.std().to_numpy()
        a, rho = [], []
        for i, j in enumerate(nn):
            if nn[j] == i and i < j:
                a.append(np.log((s[i] ** 2 + s[j] ** 2 - 2 * R[i, j] * s[i] * s[j]) / (s[i] * s[j])))
                rho.append(R[i, j])
        noise = np.mean((1 + np.array(rho)) ** 2) / len(x)
        rows.append({"year": int(year), "pairs": len(a), "median_rho": float(np.median(rho)), "max_rho": float(max(rho)),
                     "dispersion": float(np.sqrt(max(np.var(a, ddof=1) - noise, 0)))})
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    d = float(np.sqrt(np.mean(t.dispersion**2)))
    print("root-mean-square dispersion", round(d, 3))
    write_json(root / "results" / "metadata" / "phase2_calibration.json",
               {"recorded_utc": now(), "data": f"cached adjusted closes to {END} (version 1 development period)",
                "by_year": rows, "peer_dispersion_rms": d})


if __name__ == "__main__":
    main()
