"""Cross-dataset transfer: score the TEST set of --tgt with final models trained on --src (no retraining).
python scripts/transfer.py --exp lf_m0 --src ucf --tgt xd
Writes results/transfer_<exp>_<src>2<tgt>_s<seed>/scores_<tgt>.npz + metrics.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from vadlf.models.lf import LFNet  # noqa: E402
from vadlf.train.train_lf import score_videos, DEFAULTS  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402
from eval_scores import eval_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="lf_m0"); ap.add_argument("--src", required=True); ap.add_argument("--tgt", required=True)
a = ap.parse_args()
for d in sorted(ROOT.glob(f"results/{a.exp}_{a.src}_s*")):
    if not (d / "model.pt").exists():
        continue
    seed = d.name.rsplit("_s", 1)[1]
    cfg = {**DEFAULTS, **json.loads((d / "train_log.json").read_text())["_meta"]["cfg"]}
    m = LFNet(512, cfg["d"], cfg["layers"], cfg["heads"], cfg["window"], cfg["drop"], cfg["mode"], cfg["norm"],
              l_input=cfg["l_input"], res_win=cfg["res_win"], delta_in=cfg["delta_in"]).cuda()
    m.load_state_dict(torch.load(d / "model.pt")); m.eval()
    sc, _ = score_videos(m, a.tgt, "clip", "test", 0, "cuda", cfg["tta_crops"], cfg["smooth_out"])
    od = ROOT / f"results/transfer_{a.exp}_{a.src}2{a.tgt}_s{seed}"
    save_scores(od / f"scores_{a.tgt}.npz", {k: v["s"] for k, v in sc.items()}, model=str(d.relative_to(ROOT)), src=a.src)
    r = eval_file(od / f"scores_{a.tgt}.npz", a.tgt, n_boot=1000)
    print(od.name, {k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")}, flush=True)
