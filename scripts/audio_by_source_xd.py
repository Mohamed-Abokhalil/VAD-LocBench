"""XD-Violence audio gains stratified by source type: movie clips ('<Title>.<Year>__#...') vs online videos
('v=<id>__#...'). For each detector pair (with / without audio), Macro-AUROC over the mixed anomalous test videos of each
stratum (seed-averaged per-video AUROC) with a paired video bootstrap CI of the difference (1000 resamples).
Writes results/analysis/audio_by_source_xd.json"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import registry as reg  # noqa: E402
from vadlf.eval.io import load_gt, load_scores, build_videos  # noqa: E402
from vadlf.utils import write_json  # noqa: E402

gts, gm = load_gt(ROOT / "data/annotations/xd/test_gt.npz")
mixed = [k for k, g in gts.items() if g.any() and (g == 0).any()]
stratum = {k: ("online" if k.startswith("v=") else "movie") for k in mixed}


def per_video(key):
    acc = []
    for f in reg.files(key, "xd"):
        sc, sm = load_scores(f)
        vids = {v.name: v for v in build_videos(sc, sm, gts, gm)}
        acc.append([roc_auc_score(vids[k].gt, vids[k].scores) for k in mixed])
    return np.mean(acc, axis=0)


rng = np.random.default_rng(0)
out = {"n": {s: int(sum(1 for k in mixed if stratum[k] == s)) for s in ("movie", "online")}}
for a, b in (("vadclip_av", "vadclip_rt"), ("dsanet_av", "dsanet_rt"), ("lfmil_av", "lfmil")):
    A, Bv = per_video(a), per_video(b)
    res = {}
    for s in ("movie", "online"):
        idx = np.array([i for i, k in enumerate(mixed) if stratum[k] == s])
        d = A[idx] - Bv[idx]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        res[s] = dict(macro_with=float(A[idx].mean()), macro_without=float(Bv[idx].mean()), delta=float(d.mean()),
                      ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(len(idx)))
    out[f"{a}|{b}"] = res
    print(a, {s: (round(100 * r["delta"], 1), [round(100 * c, 1) for c in r["ci"]]) for s, r in res.items()})
write_json(ROOT / "results/analysis/audio_by_source_xd.json", out, note="Macro over mixed anomalous videos")
