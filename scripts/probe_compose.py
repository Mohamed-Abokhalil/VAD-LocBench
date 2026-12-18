"""VAL-only: post-hoc factorised composition s(v,t) = P(v)^g * u(v,t), u = within-video percentile of the
localisation map a(v,t), P(v) = video-level score (top-k mean of a, or the model's video head)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.models.lf import LFNet  # noqa
from vadlf.train.train_lf import score_videos, DEFAULTS  # noqa
from vadlf.eval import Video, frame_metrics, event_map, operating_points  # noqa
from vadlf.eval.io import load_gt, upsample  # noqa

gts, _ = load_gt(ROOT / "data/annotations/ucf/val_gt.npz")


def topk(a, div=16):
    k = len(a) // div + 1
    return np.sort(a)[-k:].mean()


def comp(sc, kind, g=1.0):
    out = {}
    for k, v in sc.items():
        a = v["a"]
        u = (rankdata(a) - 0.5) / len(a)
        if kind == "raw":
            out[k] = a
        elif kind == "P_topk":
            out[k] = topk(a) ** g * u
        elif kind == "P_topk_add":
            out[k] = topk(a) + 0.1 * u
    return out


res = {}
for seed in (0, 1, 2):
    d = ROOT / f"results/dev/ucf_v8/mil_s{seed}"
    cfg = {**DEFAULTS, **json.loads((d / "train_log.json").read_text())["_meta"]["cfg"]}
    m = LFNet(512, cfg["d"], cfg["layers"], cfg["heads"], cfg["window"], cfg["drop"], cfg["mode"], cfg["norm"]).cuda()
    m.load_state_dict(torch.load(d / "model.pt")); m.eval()
    sc, _ = score_videos(m, "ucf", "clip", "val", 0, "cuda", tta=True)
    for kind, g in (("raw", 1), ("P_topk", 1), ("P_topk", 2), ("P_topk", 4), ("P_topk_add", 1)):
        s = comp(sc, kind, g)
        vids = [Video(k, upsample(s[k], gg.size), gg) for k, gg in gts.items()]
        fm = frame_metrics(vids); ev = event_map(vids)["event_map_avg"]; op = operating_points(vids, fprs=(0.01,))
        r = dict(micro=fm["micro_auroc"], ap=fm["micro_ap"], within=fm["within_auroc"], macro=fm["macro_auroc"], ev=ev,
                 rec1=op["frame_recall@fpr0.01"])
        res.setdefault(f"{kind}_g{g}", []).append(r)
for k, rs in res.items():
    print(k, {m_: round(float(np.mean([r[m_] for r in rs])), 4) for m_ in rs[0]})
(ROOT / "results/dev_probe/compose_val.json").write_text(json.dumps(res, indent=1))
