"""How pair-weighting affects Within-AUROC vs Macro-AUROC, per dataset.

Within-AUROC = sum_v w_v A_v / sum_v w_v with w_v = n_pos(v) * n_neg(v) (pair count of mixed video v);
Macro-AUROC  = mean_v A_v (unweighted). Both are means of the SAME per-video AUROCs A_v; only the weights differ.
For every test score file of a dataset we compute:
  * per-video AUROCs, Within and Macro (checked against the toolkit),
  * video-bootstrap SE of both (2000 resamples) and their ratio,
  * leave-top-5-weighted-videos-out change of Within,
and per dataset: N_eff = (sum w)^2 / sum w^2, the pair share of the top-k videos (names, classes), the analytic SE ratio
sqrt(N / N_eff) under i.i.d. per-video AUROCs, and the Spearman correlation between detectors' Within and
Within-without-top-5 (ranking stability).
Writes results/analysis/metric_weighting.json
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.eval.io import load_gt, load_scores, build_videos  # noqa
from vadlf.utils import write_json  # noqa


# Registry entries added after this analysis was run (Qwen3-VL-8B teacher); they are not part of it, so the results
# JSON is reproduced exactly from the released scores.
LATER = {"lfmil_T8b", "vadclip_T8b", "dsanet_T8b"}


def score_files(ds):
    """All score files of the registry detectors analysed in the paper (without the later 8B-teacher entries)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import registry as reg
    return sorted(str(f) for k in reg.R if k not in LATER for f in reg.files(k, ds))


def main(B=2000):
    out = {}
    rng = np.random.default_rng(0)
    for ds in ("ucf", "xd", "sh"):
        gts, gm = load_gt(ROOT / f"data/annotations/{ds}/test_gt.npz")
        mixed = [k for k, g in gts.items() if g.any() and (g == 0).any()]
        w = np.array([float(gts[k].sum()) * float((gts[k] == 0).sum()) for k in mixed])
        order = np.argsort(-w)
        neff = float(w.sum() ** 2 / (w ** 2).sum())
        top = [dict(video=mixed[i], cls=gm.get("classes", {}).get(mixed[i], ""), pair_share=float(w[i] / w.sum()),
                    n_frames=int(gts[mixed[i]].size), pos_frac=float(gts[mixed[i]].mean())) for i in order[:10]]
        top5 = set(order[:5].tolist())
        res = dict(n_mixed=len(mixed), neff=neff, analytic_se_ratio=float(np.sqrt(len(mixed) / neff)),
                   top1_share=float(w[order[0]] / w.sum()), top5_share=float(w[order[:5]].sum() / w.sum()),
                   top10_share=float(w[order[:10]].sum() / w.sum()), top_videos=top, detectors={})
        idx = rng.integers(0, len(mixed), (B, len(mixed)))
        for f in score_files(ds):
            sc, sm = load_scores(f)
            vids = {v.name: v for v in build_videos(sc, sm, gts, gm)}
            A = np.array([roc_auc_score(vids[k].gt, vids[k].scores) for k in mixed])
            within = float((w * A).sum() / w.sum()); macro = float(A.mean())
            bw = (w[idx] * A[idx]).sum(1) / w[idx].sum(1); bm = A[idx].mean(1)
            keep = np.array([i not in top5 for i in range(len(mixed))])
            name = str(Path(f).parent.name)
            res["detectors"][name] = dict(within=within, macro=macro, se_within=float(bw.std()), se_macro=float(bm.std()),
                                          se_ratio=float(bw.std() / bm.std()) if bm.std() > 0 else None,
                                          within_wo_top5=float((w[keep] * A[keep]).sum() / w[keep].sum()),
                                          per_video_auroc_sd=float(A.std()))
        d = res["detectors"]
        if d:
            rr = [v["se_ratio"] for v in d.values() if v["se_ratio"] is not None]; res["mean_se_ratio"] = float(np.mean(rr)); res["median_se_ratio"] = float(np.median(rr))
            a = [v["within"] for v in d.values()]; b = [v["within_wo_top5"] for v in d.values()]
            res["spearman_within_vs_wo_top5"] = float(spearmanr(a, b).statistic)
            res["mean_abs_change_wo_top5"] = float(np.mean(np.abs(np.array(a) - np.array(b))))
            res["n_detectors"] = len(d)
        out[ds] = res
        print(ds, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k not in ("top_videos", "detectors")})
    write_json(ROOT / "results/analysis/metric_weighting.json", out, note="pair-weighting analysis (test GT, all score files)")


if __name__ == "__main__":
    main()
