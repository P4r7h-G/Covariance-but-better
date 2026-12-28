"""Command-line interface: python -m covariancelab <command>."""
from __future__ import annotations

import argparse
import json
import sys


def _run(a):
    from .config import Paths, load_config
    from .experiments import pipeline as pl
    cfg = load_config(a.config)
    P = Paths(cfg["name"]).make()
    stages = ["validation", "protocol", "test", "analyse", "figures"] if a.stage == "all" else [a.stage]
    if a.fresh:
        import shutil
        if cfg["name"] != "quick":
            raise SystemExit("--fresh is only allowed for the quick demonstration run")
        for d in (P.raw, P.tables, P.figures, P.meta):
            shutil.rmtree(d, ignore_errors=True)
        P.make()
    if "validation" in stages:
        print("selection:", json.dumps(pl.run_validation(cfg, P), indent=1))
    if "protocol" in stages:
        sel = json.loads((P.meta / "selection.json").read_text())
        print("protocol sha256:", pl.freeze_protocol(cfg, P, sel))
    if "test" in stages:
        pl.run_test(cfg, P)
    if "analyse" in stages:
        from .experiments.analysis import analyse
        analyse(cfg, P)
    if "figures" in stages:
        from .experiments.figures import make_figures
        make_figures(P)
    print("done:", P.tables)
    return 0


def _price(a):
    import numpy as np
    from .derivatives import Contract, Market, delta, price
    from .sensitivities import price_sensitivity
    v = np.array(a.vol)
    R = np.full((len(v), len(v)), a.rho)
    np.fill_diagonal(R, 1)
    cov, n = R * np.outer(v, v), len(v)
    w = tuple(np.full(n, 1 / n)) if a.kind == "basket" else None
    k = {"call": 1, "basket": n}.get(a.kind, 2)
    c = Contract(a.kind, tuple(range(k)), a.maturity, a.strike, w)
    m = Market(np.array(a.spot, float), a.rate, 0.0)
    print(f"price  {price(c, m, cov):.6f}" + ("  (moment-matched approximation)" if a.kind == "basket" else ""))
    print("delta ", np.round(delta(c, m, cov), 6))
    print("dP/dCov (symmetric convention)\n", np.round(price_sensitivity(c, m, cov).G, 6))
    return 0


def _historical(a):
    from .experiments.historical import run_historical
    return run_historical(a.config, download=a.accept_yahoo_terms, sample=a.sample, prices=a.prices)


def _sample(a):
    from .data.sample import write_sample
    print("wrote", write_sample())
    return 0


def _report(a):
    from .experiments.reporting import build_reports
    build_reports()
    return 0


def _release(a):
    from .experiments.release import build_zip
    print("wrote", build_zip())
    return 0


def _phase2(a):
    from .config import Paths, load_config
    from .phase2 import protocol as pt
    from .phase2.analysis import analyse
    from .phase2.figures import make_figures
    cfg = load_config(a.config)
    P = Paths(cfg["name"])
    prot = P.meta / "protocol.json"
    if a.action in ("run", "analyse"):
        sel = json.loads(prot.read_text())["selection"] if prot.exists() else None
        for split in ([a.split] if a.split else ["development", "validation"]):
            if a.action == "run":
                from .phase2.run import run_split
                run_split(cfg, split)
            analyse(cfg, split, sel)
            make_figures(cfg, split)
        print("done:", P.tables)
    elif a.action == "pairs":
        from .phase2.pairs import run_pairs
        sel = json.loads(prot.read_text())["selection"]
        pcfg = load_config(a.pairs_config)
        splits = [a.split] if a.split else ["development", "validation"]
        out = {sp: run_pairs(pcfg, sp, sel)["categories"] for sp in splits}
        print(json.dumps(out, indent=1, default=str))
    elif a.action == "draft":
        print(json.dumps(pt.draft(cfg, a.replicates, load_config(a.pairs_config)), indent=1))
    elif a.action == "seal":
        print(json.dumps(pt.seal(P), indent=1))
    elif a.action == "verify":
        print("protocol unchanged since sealing:", pt.verify(P))
    elif a.action == "rehearse":
        print(json.dumps(pt.rehearse(cfg), indent=1, default=str))
    elif a.action == "confirm":
        out = pt.confirm(cfg, load_config(a.pairs_config))
        make_figures(cfg, "confirmation")
        print(json.dumps(out, indent=1, default=str))
    return 0


def _phase3(a):
    from .config import load_config
    from .phase3.run import analyse_development, run_split
    cfg = load_config(a.config)
    out = run_split(cfg) if a.action == "run" else None
    if a.action == "analyse" or cfg["split"] == "development":
        from pathlib import Path
        target = out or Path("results/phase3") / cfg["name"]
        print(analyse_development(target))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="covariancelab")
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("run", help="simulation experiment: validation, protocol, sealed test, tables, figures")
    r.add_argument("--config", default="configs/quick.yaml")
    r.add_argument("--stage", default="all", choices=["all", "validation", "protocol", "test", "analyse", "figures"])
    r.add_argument("--fresh", action="store_true", help="delete previous quick-run output first")
    r.set_defaults(fn=_run)
    q = s.add_parser("price", help="price one contract")
    q.add_argument("--kind", default="exchange", choices=["call", "exchange", "spread", "basket", "worst_of"])
    q.add_argument("--spot", type=float, nargs="+", default=[100, 100])
    q.add_argument("--vol", type=float, nargs="+", default=[0.3, 0.25])
    q.add_argument("--rho", type=float, default=0.5)
    q.add_argument("--strike", type=float, default=0.0)
    q.add_argument("--maturity", type=float, default=0.25)
    q.add_argument("--rate", type=float, default=0.03)
    q.set_defaults(fn=_price)
    h = s.add_parser("historical", help="walk-forward hedging study on equity prices")
    h.add_argument("--config", default="configs/historical.yaml")
    h.add_argument("--prices", help="CSV of adjusted prices you are entitled to use")
    h.add_argument("--accept-yahoo-terms", action="store_true", help="allow the opt-in yfinance download")
    h.add_argument("--sample", action="store_true", help="run on the bundled synthetic sample (offline)")
    h.set_defaults(fn=_historical)
    f = s.add_parser("phase2", help="Phase II: shrinkage and options on highly correlated pairs")
    f.add_argument("action", choices=["run", "analyse", "pairs", "draft", "seal", "verify", "rehearse", "confirm"],
                   help="run = development and validation simulations; confirm = open the sealed confirmation data, once")
    f.add_argument("--config", default="configs/phase2_quick.yaml")
    f.add_argument("--pairs-config", default="configs/phase2_pairs.yaml")
    f.add_argument("--replicates", type=int, default=1000, help="confirmation replicates written by `draft`")
    f.add_argument("--split", choices=["development", "validation"])
    f.set_defaults(fn=_phase2)
    p3 = s.add_parser("phase3", help="Phase III: distortion, subspaces and estimator selection")
    p3.add_argument("action", choices=["run", "analyse"])
    p3.add_argument("--config", default="configs/phase3_quick.yaml")
    p3.set_defaults(fn=_phase3)
    s.add_parser("sample-data", help="regenerate data/sample").set_defaults(fn=_sample)
    s.add_parser("report", help="regenerate reports from result files").set_defaults(fn=_report)
    s.add_parser("release", help="build the release ZIP").set_defaults(fn=_release)
    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (FileNotFoundError, RuntimeError, ConnectionError, PermissionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
