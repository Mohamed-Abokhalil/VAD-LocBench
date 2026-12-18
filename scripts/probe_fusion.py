"""VAL-only complementarity check: per-video z-scored MIL (dev models, 3 seeds) + VLM teacher scores."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.models.lf import LFNet  # noqa
from vadlf.train.train_lf import score_videos, DEFAULTS  # noqa
from vadlf.eval import Video, frame_metrics  # noqa
from vadlf.eval.io import load_gt, upsample  # noqa

cache = ROOT / "data/vlm_cache" / (sys.argv[1] if len(sys.argv) > 1 else "Qwen3-VL-4B-Instruct/W8_F4")
gts, _ = load_gt(ROOT / "data/annotations/ucf/val_gt.npz")
names = [k for k, g in gts.items() if g.any()]
z = lambda x: (x - x.mean()) / (x.std() + 1e-6)
res = {}
for seed in (0, 1, 2):
    d = ROOT / f"results/dev/ucf_v8/mil_s{seed}"
    cfg = {**DEFAULTS, **json.loads((d / "train_log.json").read_text())["_meta"]["cfg"]}
    m = LFNet(512, cfg["d"], cfg["layers"], cfg["heads"], cfg["window"], cfg["drop"], cfg["mode"], cfg["norm"]).cuda()
    m.load_state_dict(torch.load(d / "model.pt")); m.eval()
    sc, _ = score_videos(m, "ucf", "clip", "val", 0, "cuda", tta=True)
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        vids = []
        for k in names:
            a = sc[k]["a"]; q = np.load(cache / f"{k}.npy")
            vids.append(Video(k, upsample((1 - w) * z(a) + w * z(q), gts[k].size), gts[k]))
        r = frame_metrics(vids)
        res.setdefault(w, []).append((r["within_auroc"], r["macro_auroc"]))
for w, v in res.items():
    v = np.array(v); print(f"w_vlm={w}: within {v[:,0].mean():.4f}±{v[:,0].std():.4f} macro {v[:,1].mean():.4f}")
(ROOT / f"results/dev_probe/fusion_mil_vlm_val_{cache.name}.json").write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1))
