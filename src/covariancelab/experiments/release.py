"""Build the release ZIP from an allow-list, so licensed or private data cannot slip in."""
from __future__ import annotations

import json
import zipfile

from ..config import environment, find_root, now, source_hash

FILES = ["README.md", "LICENSE", "pyproject.toml", "requirements.txt", ".gitignore", "data/README.md"]
TREES = ["src", "app", "configs", "tests", "scripts", "notebooks", "reports", "docs", "assets", "data/sample",
         "results/tables", "results/figures", "results/metadata", "results/phase3", ".streamlit", ".github"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", "raw", "cache", "external"}
SKIP_NAMES = {"secrets.toml"}


def members(root):
    for f in FILES:
        yield root / f
    for t in TREES:
        for p in sorted((root / t).rglob("*")):
            rel = p.relative_to(root)
            if (p.is_file() and not SKIP_PARTS & set(rel.parts) and p.name not in SKIP_NAMES and p.suffix != ".pyc"
                    and not any(x.endswith(".egg-info") for x in rel.parts) and "option-chain" not in p.name.lower()):
                yield p


def build_zip(name: str = "covariancelab"):
    root = find_root()
    missing = [f for f in FILES if not (root / f).exists()]
    if missing:
        raise FileNotFoundError(f"release is incomplete, missing: {missing}")
    out = root / "dist" / f"{name}.zip"
    out.parent.mkdir(exist_ok=True)
    paths = list(dict.fromkeys(members(root)))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in paths:
            z.write(p, f"{name}/{p.relative_to(root).as_posix()}")
        z.writestr(f"{name}/RELEASE.json", json.dumps({"built_utc": now(), "files": len(paths), "source_sha256": source_hash(),
                                                       "environment": environment()}, indent=1))
    return out
