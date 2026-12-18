"""Selection-asymmetry control: retrain LF-MIL with the exact configuration of results/lf_m0_{ds}_s{seed}
but keep the FINAL iterate (no validation epoch selection), as done for the retrained baselines.
Usage: run_lf_final_iter.py --ds ucf --seed 0   -> results/lf_m0last_{ds}_s{seed}/ (scores + metrics)"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from vadlf.train.train_lf import train  # noqa: E402
from eval_scores import eval_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True)
ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args()
src = ROOT / f"results/lf_m0_{a.ds}_s{a.seed}/train_log.json"
cfg = dict(json.loads(src.read_text())["_meta"]["cfg"])
cfg["select"] = "last"
exp = f"lf_m0last_{a.ds}_s{a.seed}"
od = train(cfg, a.seed, exp)
r = eval_file(od / f"scores_{a.ds}.npz", a.ds, n_boot=1000)
print(exp, {k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})
