"""Check shrinkage estimators against reference code in the direction Phase II uses: the near-duplicate spread.

Version 1 compared whole matrices in Frobenius norm, which is blind to errors in the smallest eigenvalue. This compares
a' C a for a = (1, -1, 0, ...). The references were downloaded by scripts/verify_shrinkage.py and are not redistributed.
"""
import sys

import numpy as np
import pandas as pd

from covariancelab.config import find_root, now, write_json
from covariancelab.covariance.static import lw_constant_corr, lw_identity, nonlinear_shrinkage
from covariancelab.phase2.simulate import T_MAX, Cell, build, make_draw

sys.path.insert(0, str(find_root() / "scripts"))


def lw_identity_formula(X):
    """Ledoit and Wolf (2004) written out from the paper, with the mean removed and divisor T."""
    T, n = X.shape
    Y = X - X.mean(0)
    S = Y.T @ Y / T
    m = np.trace(S) / n
    d2 = np.sum((S - m * np.eye(n)) ** 2) / n
    b2 = min(sum(np.sum((np.outer(y, y) - S) ** 2) for y in Y) / T**2 / n, d2)
    return (b2 / d2 * m * np.eye(n) + (1 - b2 / d2) * S) * T / (T - 1)


def main():
    from verify_shrinkage import CACHE, load_references
    if not (CACHE / "covCor_reference.py").exists():
        raise SystemExit("reference code is not cached; run scripts/verify_shrinkage.py first")
    cov_cor, nls = load_references()
    rows = []
    for n, T in ((10, 252), (25, 252), (50, 252), (100, 252), (25, 63)):
        for rho in (0.5, 0.95, 0.99, 0.999):
            X = build(Cell("t", "factor", "static", rho, 1.0, n, T), make_draw(1, "development", n), 0.4).returns[T_MAX - T: T_MAX]
            q = lambda C: float(C[0, 0] + C[1, 1] - 2 * C[0, 1])
            for name, a, b in (("lw_cc", lw_constant_corr(X)[0], np.asarray(cov_cor(pd.DataFrame(X)))),
                               ("nls", nonlinear_shrinkage(X), nls(X)), ("lw_identity", lw_identity(X)[0], lw_identity_formula(X))):
                rows.append({"estimator": name, "n": n, "T": T, "rho": rho, "spread_variance_rel_diff": q(a) / q(b) - 1})
    t = pd.DataFrame(rows)
    worst = t.groupby("estimator").spread_variance_rel_diff.apply(lambda x: float(x.abs().max())).to_dict()
    print(worst)
    write_json(find_root() / "results" / "metadata" / "phase2_estimator_verification.json", {
        "recorded_utc": now(), "references": {"lw_cc": "covCor.py, pald22/covShrinkage", "nls": "PyPI nonlinshrink 0.7 (third party)",
                                              "lw_identity": "formula in Ledoit and Wolf (2004), written out independently"},
        "max_abs_relative_difference_in_spread_variance": worst, "comparisons": rows})
    assert max(worst.values()) < 1e-6


if __name__ == "__main__":
    main()
