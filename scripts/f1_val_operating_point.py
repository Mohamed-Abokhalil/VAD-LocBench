"""A7: event F1@tIoU at an operating point chosen on VALIDATION (UCF only: frame-level val labels exist).
For each seed model: score val videos, pick theta (percentile scale) maximising mean F1 over tIoU 0.1-0.5 on val,
then apply the same percentile theta to the test scores of that model. Writes results/analysis/f1_val_op_<exp>.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.models.lf import LFNet  # noqa: E402
from vadlf.train.train_lf import score_videos, DEFAULTS  # noqa: E402
from vadlf.eval import Video  # noqa: E402
from vadlf.eval.events import f1_at_threshold, TIOUS  # noqa: E402
from vadlf.eval.io import load_gt, load_scores, build_videos, upsample  # noqa: E402
from vadlf.utils import write_json  # noqa: E402

GRID = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]   # widened: val optimum hit the 0.80 edge
vg, _ = load_gt(ROOT / "data/annotations/ucf/val_gt.npz")
tg, tm = load_gt(ROOT / "data/annotations/ucf/test_gt.npz")
for exp in ("lf_m0_ucf", "lf_m1_ucf"):
    per = []
    for d in sorted(ROOT.glob(f"results/{exp}_s*")):
        cfg = {**DEFAULTS, **json.loads((d / "train_log.json").read_text())["_meta"]["cfg"]}
        m = LFNet(512, cfg["d"], cfg["layers"], cfg["heads"], cfg["window"], cfg["drop"], cfg["mode"], cfg["norm"]).cuda()
        m.load_state_dict(torch.load(d / "model.pt")); m.eval()
        sc, _ = score_videos(m, "ucf", "clip", "val", 0, "cuda", cfg["tta_crops"])
        vv = [Video(k, upsample(sc[k]["s"], g.size), g) for k, g in vg.items()]
        best = max(GRID, key=lambda th: np.mean([f1_at_threshold(vv, th)[f"f1@{t}"] for t in TIOUS]))
        s, smeta = load_scores(d / "scores_ucf.npz")
        tv = build_videos(s, smeta, tg, tm)
        r = f1_at_threshold(tv, best)
        per.append(dict(run=d.name, theta=best, **{f"f1@{t}": r[f"f1@{t}"] for t in TIOUS},
                        f1_avg=float(np.mean([r[f"f1@{t}"] for t in TIOUS]))))
        print(per[-1], flush=True)
    write_json(ROOT / f"results/analysis/f1_val_op_{exp}.json",
               dict(per_seed=per, mean_f1_avg=float(np.mean([p["f1_avg"] for p in per])),
                    std_f1_avg=float(np.std([p["f1_avg"] for p in per], ddof=1))))
