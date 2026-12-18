"""Measured quality of the caption->label rule used for the UCF validation GT.

The same written rule was applied blind to the UCA captions of the 140 anomalous UCF-Crime TEST videos
(data/annotations/ucf/test_caption_labels.json, committed before this comparison). Here the derived masks are compared
with the OFFICIAL test annotation:
  * frame-level precision / recall / F1 / IoU (pooled over the 140 videos and per video, mean and median)
  * agreement on which anomalous videos are "mixed" (rule yields a non-empty interval)
  * reference rules: keyword-lexicon rule, union of all captions, whole video
  * downstream: do detectors rank the same under caption-derived GT as under official GT? (Within/Macro-AUROC of every
    UCF score file; Spearman/Kendall with permutation p-values)
Writes data/annotations/ucf/test_gt_caption.npz and results/label_quality/caption_rule_agreement.json
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.data.make_val import load_uca, uca_gt, FPS_UCF  # noqa
from vadlf.eval.io import load_gt, load_scores, build_videos  # noqa
from vadlf.eval import frame_metrics  # noqa
from vadlf.utils import write_json  # noqa


def prf(pred, gt):
    tp = np.logical_and(pred, gt).sum(); fp = np.logical_and(pred, ~gt).sum(); fn = np.logical_and(~pred, gt).sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return dict(precision=float(p), recall=float(r), f1=float(f), iou=float(iou))


def main():
    lab = json.loads((ROOT / "data/annotations/ucf/test_caption_labels.json").read_text(encoding="utf-8"))
    uca = load_uca()
    gts, meta = load_gt(ROOT / "data/annotations/ucf/test_gt.npz")
    rules = {"caption_rule": {}, "lexicon_v1": {}, "all_captions": {}, "whole_video": {}}
    for k, g in gts.items():
        cls = meta["classes"][k]
        if cls == "Normal":
            continue
        n = g.size; e = uca[k]
        m = np.zeros(n, bool)
        for i in lab[k]:
            st, en = e["timestamps"][i]
            m[max(0, int(round(st * FPS_UCF))):min(n, int(round(en * FPS_UCF)))] = True
        rules["caption_rule"][k] = m
        rules["lexicon_v1"][k] = uca_gt(e, cls, n)[0].astype(bool)
        a = np.zeros(n, bool)
        for st, en in e["timestamps"]:
            a[max(0, int(round(st * FPS_UCF))):min(n, int(round(en * FPS_UCF)))] = True
        rules["all_captions"][k] = a
        rules["whole_video"][k] = np.ones(n, bool)
    anom = list(rules["caption_rule"])
    res = {"n_anomalous_test_videos": len(anom)}
    for rn, d in rules.items():
        pooled = prf(np.concatenate([d[k] for k in anom]), np.concatenate([gts[k].astype(bool) for k in anom]))
        per = [prf(d[k], gts[k].astype(bool)) for k in anom]
        nonempty = [k for k in anom if d[k].any()]
        per_ne = [prf(d[k], gts[k].astype(bool)) for k in nonempty]
        res[rn] = dict(pooled=pooled,
                       per_video_mean={m: float(np.mean([p[m] for p in per])) for m in pooled},
                       per_video_median={m: float(np.median([p[m] for p in per])) for m in pooled},
                       per_video_mean_nonempty={m: float(np.mean([p[m] for p in per_ne])) for m in pooled} if per_ne else None,
                       n_nonempty=len(nonempty), frac_mixed_agree=len(nonempty) / len(anom),
                       frac_iou_ge_0_5=float(np.mean([p["iou"] >= 0.5 for p in per])),
                       frac_overlap_any=float(np.mean([p["iou"] > 0 for p in per])))
    # per class (caption rule)
    bycls = {}
    for k in anom:
        bycls.setdefault(meta["classes"][k], []).append(prf(rules["caption_rule"][k], gts[k].astype(bool))["iou"])
    res["caption_rule"]["per_class_iou_mean"] = {c: [float(np.mean(v)), len(v)] for c, v in sorted(bycls.items())}
    # derived GT file in the official format (normal videos all-zero)
    cap = {k: (rules["caption_rule"][k].astype(np.uint8) if k in rules["caption_rule"] else np.zeros_like(g)) for k, g in gts.items()}
    m2 = dict(meta); m2["source"] = "caption rule applied to UCA test captions (quality check only)"
    tmp = ROOT / "data/annotations/ucf/test_gt_caption.tmp.npz"
    np.savez_compressed(tmp, __meta__=np.array(json.dumps(m2)), **cap)
    tmp.replace(ROOT / "data/annotations/ucf/test_gt_caption.npz")
    capg, capm = load_gt(ROOT / "data/annotations/ucf/test_gt_caption.npz")
    # downstream ranking agreement: one entry per DETECTOR of the paper (scripts/registry.py; seed runs averaged).
    # Round 3: the reference video classifier, training-free probes, controls and duplicate files are excluded.
    sys.path.insert(0, str(ROOT / "scripts"))
    import registry as reg
    keys = [k for k, v in reg.R.items() if v["group"] != "R" and v["src"] != "ours (control)"
            and reg.files(k, "ucf")]
    rows, file_rows, seen = [], [], set()
    for k in keys:
        runs = []
        for f in reg.files(k, "ucf"):
            f = str(f)
            if f in seen:
                continue
            seen.add(f)
            sc, sm = load_scores(f)
            vo = frame_metrics(build_videos(sc, sm, gts, meta))
            vc = frame_metrics(build_videos(sc, sm, capg, capm))
            runs.append(dict(within_official=vo["within_auroc"], within_caption=vc["within_auroc"],
                             macro_official=vo["macro_auroc"], macro_caption=vc["macro_auroc"]))
            file_rows.append(f)
        if runs:
            rows.append(dict(file=k, name=reg.R[k]["name"], n_runs=len(runs),
                             **{c: float(np.mean([x[c] for x in runs])) for c in runs[0]}))
    res["n_score_files"] = len(file_rows)
    rng = np.random.default_rng(0)
    for m in ("within", "macro"):
        a = np.array([r[f"{m}_official"] for r in rows]); b = np.array([r[f"{m}_caption"] for r in rows])
        rho = spearmanr(a, b).statistic; tau = kendalltau(a, b).statistic
        perm = np.array([spearmanr(a, rng.permutation(b)).statistic for _ in range(2000)])
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(rows), len(rows))
            if len(set(i.tolist())) > 2:
                bs.append(spearmanr(a[i], b[i]).statistic)
        res[f"downstream_{m}"] = dict(n_score_files=len(rows), spearman=float(rho), kendall=float(tau),
                                      spearman_ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                                      perm_p=float((np.sum(perm >= rho) + 1) / (len(perm) + 1)),
                                      mean_abs_diff=float(np.mean(np.abs(a - b))))
    # fine-grained: pairwise ordering agreement for near-tied pairs (|official difference| below a threshold)
    for m in ("within", "macro"):
        a = np.array([r[f"{m}_official"] for r in rows]); b = np.array([r[f"{m}_caption"] for r in rows])
        for thr in (0.01, 0.02, 0.05):
            agree, tot = 0, 0
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    d = a[i] - a[j]
                    if 0 < abs(d) < thr:
                        tot += 1; agree += int(np.sign(d) == np.sign(b[i] - b[j]))
            res[f"pairwise_{m}_lt{int(thr * 100)}pt"] = dict(n_pairs=tot, agreement=agree / tot if tot else None)
    res["downstream_rows"] = rows
    write_json(ROOT / "results/label_quality/caption_rule_agreement.json", res,
               note="caption rule vs official UCF test GT; labels committed before comparison")
    for rn in rules:
        print(rn, {k: round(v, 3) for k, v in res[rn]["pooled"].items()}, "per-video mean IoU",
              round(res[rn]["per_video_mean"]["iou"], 3), "nonempty", res[rn]["n_nonempty"])
    print({m: res[f"downstream_{m}"] for m in ("within", "macro")})


if __name__ == "__main__":
    main()
