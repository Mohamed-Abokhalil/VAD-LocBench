"""Review-round analyses (results/analysis/*.json):
 A2  effective number of videos behind Within (pair-weight concentration) vs Macro; CI widths
 B2  event-mAP sensitivity to the proposal score ('mean' instead of 'oic') for the main comparisons
 B3  Spearman / Kendall rank correlations between pooled and within-video metrics across detectors
 C2  label-free validation diagnostic: mean within-video score dispersion (std/mean range) on anomalous VALIDATION videos
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.eval.io import load_gt, load_scores, build_videos  # noqa: E402
import vadlf.eval.events as ev  # noqa: E402
from vadlf.utils import write_json  # noqa: E402

OUT = ROOT / "results/analysis"


def neff():
    res = {}
    for ds in ("ucf", "xd", "sh"):
        gts, _ = load_gt(ROOT / f"data/annotations/{ds}/test_gt.npz")
        an = np.array([float(g.sum()) * float((g == 0).sum()) for g in gts.values() if g.any() and (g == 0).any()])
        res[ds] = dict(n_mixed=int(len(an)), neff_within=float(an.sum() ** 2 / (an ** 2).sum()),
                       top5_pair_share=float(np.sort(an)[-5:].sum() / an.sum()))
        # CI widths of our final runs
        for pre in ("lf_m1_ucf", "lf_m2_xd", "lf_m0_ucf", "lf_m0_xd"):
            if not pre.endswith(ds):
                continue
            fs = sorted(ROOT.glob(f"results/{pre}_s*/metrics_{ds}.json"))
            if fs:
                rs = [json.loads(f.read_text()) for f in fs]
                res[ds][pre] = dict(
                    within_ci_width=float(np.mean([100 * (r["within_auroc_ci_hi"] - r["within_auroc_ci_lo"]) for r in rs])),
                    macro_ci_width=float(np.mean([100 * (r["macro_auroc_ci_hi"] - r["macro_auroc_ci_lo"]) for r in rs])))
    write_json(OUT / "neff.json", res)
    return res


def event_sensitivity():
    comps = {"ucf": ["lf_m1_ucf_s0", "lf_m1_ucf_s1", "lf_m1_ucf_s2", "lf_m1_ucf_s3", "lf_m1_ucf_s4", "ckpt_desc", "ckpt_dsanet", "ckpt_vadclip"],
             "xd": ["lf_m2_xd_s0", "lf_m2_xd_s1", "lf_m2_xd_s2", "lf_m2_xd_s3", "lf_m2_xd_s4", "ckpt_desc", "ckpt_dsanet", "ckpt_bnwvad"]}
    res = {}
    for ds, exps in comps.items():
        gts, gm = load_gt(ROOT / f"data/annotations/{ds}/test_gt.npz")
        for e in exps:
            tag = "_head2" if (e == "ckpt_vadclip" and ds == "xd") else ""
            sc, sm = load_scores(ROOT / f"results/{e}/scores_{ds}{tag}.npz")
            vids = build_videos(sc, sm, gts, gm)
            out = {}
            for kind in ("oic", "mean"):
                ev.PROP_SCORE = kind
                out[kind] = ev.event_map(vids)["event_map_avg"]
            ev.PROP_SCORE = "oic"
            res[f"{ds}/{e}"] = out
    # aggregate ours over seeds
    agg = {}
    for k, v in res.items():
        ds, e = k.split("/")
        key = f"{ds}/" + (e.rsplit("_s", 1)[0] if e.startswith("lf_") else e)
        agg.setdefault(key, {"oic": [], "mean": []})
        for kind in ("oic", "mean"):
            agg[key][kind].append(v[kind])
    agg = {k: {kk: float(np.mean(vv)) for kk, vv in v.items()} for k, v in agg.items()}
    write_json(OUT / "event_sensitivity.json", dict(per_run=res, aggregated=agg))
    return agg


def rank_corr():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mf", ROOT / "scripts/core_detectors.py")
    mf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mf)
    rows = mf.collect()
    res = {}
    for ds in ("ucf", "xd"):
        pts = []
        for key in mf.METHODS:
            rs = rows.get((ds, key))
            if rs and key != "base_videoclf":
                pts.append([np.mean([r[k] for r in rs]) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc")])
        P = np.array(pts)
        pooled = P[:, 0] if ds == "ucf" else P[:, 1]
        res[ds] = dict(n_detectors=len(P),
                       spearman_pooled_within=float(spearmanr(pooled, P[:, 2])[0]),
                       spearman_pooled_macro=float(spearmanr(pooled, P[:, 3])[0]),
                       kendall_pooled_macro=float(kendalltau(pooled, P[:, 3])[0]))
    write_json(OUT / "rank_correlation.json", res)
    return res


def dispersion():
    """Label-free diagnostic on VALIDATION videos (video labels only): mean over anomalous val videos of the
    within-video std of min-max-normalised (dataset-level) scores, compared with the test Within-AUROC."""
    import torch
    from vadlf.models.lf import LFNet
    from vadlf.train.train_lf import score_videos, DEFAULTS
    from vadlf.utils import read_split
    res = {}
    for pre, ds, bb in (("lf_m0_sh", "sh", "clip"), ("lf_m0i3d_sh", "sh", "i3d"), ("lf_m0_ucf", "ucf", "clip"),
                        ("lf_m0_xd", "xd", "clip")):
        vals = []
        for d in sorted(ROOT.glob(f"results/{pre}_s*")):
            cfg = {**DEFAULTS, **json.loads((d / "train_log.json").read_text())["_meta"]["cfg"]}
            in_dim = 2048 if bb == "i3d" else 512
            m = LFNet(in_dim, cfg["d"], cfg["layers"], cfg["heads"], cfg["window"], cfg["drop"], cfg["mode"], cfg["norm"]).cuda()
            m.load_state_dict(torch.load(d / "model.pt")); m.eval()
            sc, rows = score_videos(m, ds, bb, "val", 0, "cuda", cfg["tta_crops"])
            allv = np.concatenate([sc[r["video"]]["s"] for r in rows])
            lo, hi = allv.min(), allv.max()
            stds = [float(np.std((sc[r["video"]]["s"] - lo) / (hi - lo + 1e-9))) for r in rows if int(r["label"]) == 1]
            test = json.loads((d / f"metrics_{ds}.json").read_text())
            vals.append(dict(run=d.name, val_anom_within_std=float(np.mean(stds)), test_within=test["within_auroc"]))
        res[pre] = vals
    write_json(OUT / "label_free_dispersion.json", res)
    return {k: (np.mean([x["val_anom_within_std"] for x in v]), np.mean([x["test_within"] for x in v])) for k, v in res.items()}


if __name__ == "__main__":
    print("neff", json.dumps(neff(), indent=0)[:800])
    print("rank", rank_corr())
    print("event", event_sensitivity())
    print("dispersion", dispersion())
