"""Measure replicate throughput against the number of worker processes. Usage: python scripts/throughput.py"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"

from covariancelab.config import find_root, write_json  # noqa: E402
from covariancelab.covariance.registry import REGISTRY  # noqa: E402
from covariancelab.experiments.replicate import Cell  # noqa: E402
from covariancelab.experiments.runner import _work  # noqa: E402

HED = ["sample", "lw_cc", "nls", "factor_pca", "ewma", "dcc", "direct_garch", "kalman_factor", "ds_combined", "abl_111"]


def main():
    c = Cell("throughput", "factor", 50, 252, hedge=True)
    res = {}
    for w in (3, 5, 8, 11):
        with ProcessPoolExecutor(w) as ex:
            job = lambda k: (c, "train", [k, k + 1], 1, list(REGISTRY), HED, {}, 4096, 32768)
            list(ex.map(_work, [job(10**6 + i) for i in range(w)]))      # warm up imports and JIT caches
            t = time.perf_counter()
            list(ex.map(_work, [job(2 * i) for i in range(2 * w)]))
            s = time.perf_counter() - t
        res[w] = 4 * w / s
        print(w, "workers:", round(4 * w / s, 2), "replicates/s", round(s * w / (4 * w), 2), "s/replicate/worker", flush=True)
    write_json(find_root() / "results" / "metadata" / "throughput.json",
               {"cell": c.key, "replicates_per_second_by_workers": res})


if __name__ == "__main__":
    main()
