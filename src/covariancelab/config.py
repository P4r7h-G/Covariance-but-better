"""Configuration loading, output locations and run metadata."""
from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml

from .experiments.replicate import Cell


def find_root() -> Path:
    """Repository root: $COVARIANCELAB_ROOT, else the nearest parent of cwd or this file with configs/."""
    if os.environ.get("COVARIANCELAB_ROOT"):
        return Path(os.environ["COVARIANCELAB_ROOT"])
    for start in (Path.cwd(), Path(__file__).resolve()):
        for p in (start, *start.parents):
            if (p / "configs").is_dir() and (p / "pyproject.toml").exists():
                return p
    return Path.cwd()


def load_config(path) -> dict:
    p = Path(path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["_path"] = p.name
    cfg["_sha256"] = hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
    return cfg


def cells(cfg: dict) -> list[Cell]:
    out = []
    for stage, g in cfg["stages"].items():
        for reg, n, T, H, m in itertools.product(g["regimes"], g["n"], g["T"], g.get("H", [63]), g.get("m", [1.0])):
            out.append(Cell(stage, reg, n, T, H, float(m), bool(g.get("hedge", False))))
    return out


class Paths:
    def __init__(self, name: str, root: Path | None = None):
        r = Path(root or find_root())
        self.root, self.name = r, name
        self.raw = r / "results" / "raw" / name
        self.tables = r / "results" / "tables" / name
        self.figures = r / "results" / "figures" / name
        self.meta = r / "results" / "metadata" / name

    def make(self):
        for p in (self.raw, self.tables, self.figures, self.meta):
            p.mkdir(parents=True, exist_ok=True)
        return self


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def environment() -> dict:
    pk = {}
    for n in ("numpy", "scipy", "pandas", "scikit-learn", "statsmodels", "arch", "numba", "matplotlib", "plotly",
              "streamlit", "pyarrow", "covariancelab"):
        try:
            pk[n] = version(n)
        except PackageNotFoundError:
            pk[n] = None
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=find_root()).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                                    cwd=find_root()).stdout.strip())
    except OSError:
        rev, dirty = None, None
    return {"python": platform.python_version(), "platform": platform.platform(), "logical_cpus": os.cpu_count(),
            "packages": pk, "git_commit": rev or None, "git_dirty": dirty}


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path


def source_hash() -> str:
    """SHA-256 over package source, so results can be tied to the code that made them."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.rglob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_text(encoding="utf-8").encode())
    return h.hexdigest()
