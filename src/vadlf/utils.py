"""Shared helpers: paths, git hash, atomic JSON results."""
from __future__ import annotations

import os
import csv
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARENT = Path(os.environ.get("VAD_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "external")))


def git_hash() -> str:
    try:
        h = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def write_json(path, obj: dict, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = dict(obj)
    obj.setdefault("_meta", {}).update(dict(git=git_hash(), time=time.strftime("%Y-%m-%d %H:%M:%S"), **meta))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)
    return path


def read_split(ds: str, split: str):
    with open(ROOT / f"data/annotations/{ds}/{split}.csv") as f:
        return list(csv.DictReader(f))


def feat_path(ds: str, backbone: str, split: str, video: str) -> Path:
    sp = "test" if split == "test" else "train"   # val videos live in the train feature dir
    return ROOT / f"data/features/{ds}/{backbone}/{sp}/{video}.npy"
