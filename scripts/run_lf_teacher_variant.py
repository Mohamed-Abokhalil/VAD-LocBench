"""Stronger teacher: retrain LF-MIL+T with the exact configuration and seed of results/lf_m1_{ds}_s{seed}, changing
ONLY the teacher cache (e.g. Qwen3-VL-8B instead of 4B). Writes results/lf_m1{tag}_{ds}_s{seed}/ (scores + metrics).
Usage: run_lf_teacher_variant.py --ds ucf --seed 0 --teacher data/vlm_cache/Qwen3-VL-8B-Instruct/W8_F4_cls --tag b8"""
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
ap.add_argument("--teacher", required=True)
ap.add_argument("--tag", required=True)
a = ap.parse_args()
exp = f"lf_m1{a.tag}_{a.ds}_s{a.seed}"
if (ROOT / f"results/{exp}/metrics_{a.ds}.json").exists():
    print("done", exp); raise SystemExit
cfg = dict(json.loads((ROOT / f"results/lf_m1_{a.ds}_s{a.seed}/train_log.json").read_text())["_meta"]["cfg"])
assert cfg.get("vlm_teacher"), "source run has no teacher"
cfg["vlm_teacher"] = a.teacher
od = train(cfg, a.seed, exp)
r = eval_file(od / f"scores_{a.ds}.npz", a.ds, n_boot=1000)
print(exp, {k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})
