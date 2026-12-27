"""Check our Ledoit-Wolf estimators against independent reference implementations.

* constant-correlation shrinkage vs ``covCor.py`` from the authors' repository (pald22/covShrinkage);
* analytical nonlinear shrinkage (2020) vs the third-party package ``nonlinshrink`` 0.7.

Reference code is downloaded to data/cache (git-ignored) and is not redistributed.
Usage: python scripts/verify_nonlinear_shrinkage.py
"""
import glob
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from covariancelab.covariance.static import lw_constant_corr, nonlinear_shrinkage

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
COVCOR = "https://raw.githubusercontent.com/pald22/covShrinkage/main/covCor.py"


def load_references():
    try:
        import truststore
        truststore.inject_into_ssl()      # use the operating system's certificate store
    except ImportError:
        pass
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / "covCor_reference.py"
    if not p.exists():
        p.write_bytes(urllib.request.urlopen(COVCOR, timeout=30).read())
    src = p.read_text(encoding="utf-8").split("import pandas as pd\ndf = pd.read_csv")[0]
    a = {}
    exec(compile(src.replace("\r\n", "\n"), "covCor", "exec"), a)
    if not glob.glob(str(CACHE / "nls" / "*.whl")):
        subprocess.run([sys.executable, "-m", "pip", "download", "nonlinshrink==0.7", "--no-deps", "-d",
                        str(CACHE / "nls")], check=True)
    whl = glob.glob(str(CACHE / "nls" / "*.whl"))[0]
    b = {}
    exec(compile(zipfile.ZipFile(whl).read("nonlinshrink/nonlinshrink.py").decode(), "nonlinshrink", "exec"), b)
    return a["covCor"], b["shrink_cov"]


def main():
    cov_cor, nls_ref = load_references()
    rows = []
    for p, n in [(10, 253), (50, 253), (100, 253), (100, 127), (100, 60)]:
        X = np.random.default_rng(p + n).standard_normal((n, p)) * np.linspace(0.5, 2, p) + 0.1
        X[:, 0] += X[:, 1]
        for name, ours, ref in [("lw_constant_corr", lw_constant_corr(X)[0], np.asarray(cov_cor(pd.DataFrame(X)))),
                                ("nonlinear_2020", nonlinear_shrinkage(X), nls_ref(X))]:
            rows.append({"estimator": name, "p": p, "n": n, "relative_frobenius_diff":
                         float(np.linalg.norm(ours - ref) / np.linalg.norm(ref))})
            print(rows[-1])
    out = ROOT / "results" / "metadata" / "shrinkage_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"references": {"lw_constant_corr": COVCOR, "nonlinear_2020": "PyPI nonlinshrink 0.7"},
                               "comparisons": rows}, indent=2))
    assert max(r["relative_frobenius_diff"] for r in rows) < 1e-8


if __name__ == "__main__":
    main()
