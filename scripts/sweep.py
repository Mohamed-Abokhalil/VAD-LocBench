"""Validation-only development sweep (test is never scored: skip_test=true).

python scripts/sweep.py --name ucf_v1 --config configs/lf_ucf.yaml --seeds 0 1 2 --par 3 \
    --variant base: --variant mil:mode=mil --variant norank:w_rank=0 ...
Writes results/dev_sweeps/<name>.json with mean/std of the selected-epoch val metrics.
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / "env" / "python.exe")


def run(args):
    name, var, sets, cfg, seed = args
    exp = f"dev/{name}/{var}_s{seed}"
    log = ROOT / "results" / exp / "train_log.json"
    if not log.exists():
        cmd = [PY, "-m", "vadlf.train.train_lf", "--config", cfg, "--seed", str(seed), "--exp", exp,
               "--set", "skip_test=true", *sets]
        r = subprocess.run(cmd, cwd=ROOT / "src", capture_output=True, text=True, env={**__import__("os").environ, "PYTHONUTF8": "1"})
        if r.returncode != 0:
            return var, seed, {"error": r.stderr[-800:]}
    return var, seed, json.loads(log.read_text())["best_val"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--par", type=int, default=3)
    ap.add_argument("--variant", action="append", required=True, help="name:k=v,k=v")
    a = ap.parse_args()
    jobs = []
    for v in a.variant:
        vn, _, kv = v.partition(":")
        sets = [x for x in kv.split(",") if x]
        for s in a.seeds:
            jobs.append((a.name, vn, sets, a.config, s))
    t0 = time.time()
    with ThreadPoolExecutor(a.par) as ex:
        res = list(ex.map(run, jobs))
    table = {}
    for var, seed, r in res:
        table.setdefault(var, {})[seed] = r
    keys = ["val_within", "val_macro", "val_micro", "val_ap", "val_evmap", "val_rec1", "val_vauc_max", "epoch"]
    summary = {}
    for var, d in table.items():
        ok = [r for r in d.values() if "error" not in r]
        summary[var] = {k: [float(np.mean([r[k] for r in ok])), float(np.std([r[k] for r in ok]))] for k in keys if ok and k in ok[0]}
        summary[var]["n"] = len(ok)
        if len(ok) < len(d):
            summary[var]["errors"] = [r["error"] for r in d.values() if "error" in r][:1]
    out = ROOT / f"results/dev_sweeps/{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, runs=table, sec=time.time() - t0), indent=1))
    print(f"{'variant':16s} " + " ".join(f"{k:>14s}" for k in keys[:7]))
    for var, s in summary.items():
        print(f"{var:16s} " + " ".join(f"{s[k][0]:.4f}±{s[k][1]:.3f}" if k in s else f"{'ERR':>14s}" for k in keys[:7]))
