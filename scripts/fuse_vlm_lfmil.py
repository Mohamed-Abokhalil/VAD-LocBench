"""Pre-declared, untuned fusion of the test-time zero-shot VLM with LF-MIL+T on UCF-Crime:
for each LF-MIL+T seed, both score files are mapped to dataset-level percentile ranks on the common frame axis and
averaged with equal weight. Writes results/fusion_vlm_lfT_ucf_s{seed}/scores_ucf.npz (+ metrics)."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from vadlf.eval.io import load_scores, load_gt, build_videos, save_scores  # noqa: E402
from eval_scores import eval_file  # noqa: E402

gts, gm = load_gt(ROOT / "data/annotations/ucf/test_gt.npz")


def frame_ranks(path):
    sc, sm = load_scores(path)
    vids = build_videos(sc, sm, gts, gm)
    allv = np.concatenate([v.scores for v in vids])
    r = rankdata(allv) / len(allv)
    out, i = {}, 0
    for v in vids:
        out[v.name] = r[i:i + v.scores.size]; i += v.scores.size
    return out


vlm = frame_ranks(ROOT / "results/vlm_testtime_ucf/scores_ucf.npz")
for d in sorted(ROOT.glob("results/lf_m1_ucf_s*")):
    seed = d.name.split("_s")[-1]
    lf = frame_ranks(d / "scores_ucf.npz")
    fused = {k: 0.5 * vlm[k] + 0.5 * lf[k] for k in vlm}
    p = ROOT / f"results/fusion_vlm_lfT_ucf_s{seed}/scores_ucf.npz"
    save_scores(p, fused, resolution="frame", method="0.5*rank(VLM zero-shot)+0.5*rank(LF-MIL+T)", lf_seed=int(seed))
    r = eval_file(p, "ucf", n_boot=1000)
    print(p.parent.name, {k: round(r[k], 4) for k in ("micro_auroc", "within_auroc", "macro_auroc", "event_map_avg")})
