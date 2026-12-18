"""Agreement between metrics across ALL evaluated detectors (registry; seed families averaged; references and
plug-in variants excluded so each method counts once). Spearman rho between Micro (AUC on UCF/SH, AP on XD) and
Within / Macro / event-mAP, plus Within vs Macro; 95% bootstrap CI over detectors (5000x) and two-sided permutation p.
Writes results/analysis/rank_corr.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import registry as reg  # noqa
from vadlf.utils import write_json  # noqa

KEYS = {"micro": None, "within": "within_auroc", "macro": "macro_auroc", "evmap": "event_map_avg"}


def table(ds):
    rows = []
    for k, v in reg.R.items():
        if v["group"] == "R" or v["src"].startswith("ours") or v["src"] == "training-free" or "+T" in v["name"] or "+audio" in v["name"]:
            continue
        mf = [p for p in reg.metrics_files(k, ds) if p.exists()]
        if not mf:
            continue
        ms = [json.loads(p.read_text()) for p in mf]
        micro = "micro_ap" if ds == "xd" else "micro_auroc"
        rows.append(dict(key=k, name=v["name"], group=v["group"], n=len(ms),
                         micro=float(np.mean([m[micro] for m in ms])),
                         **{a: float(np.mean([m[b] for m in ms])) for a, b in KEYS.items() if b}))
    return rows


def corr(a, b, rng, B=5000):
    a, b = np.asarray(a), np.asarray(b)
    rho = spearmanr(a, b).statistic
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(a), len(a))
        if len(set(i)) > 2 and np.ptp(a[i]) > 0 and np.ptp(b[i]) > 0:
            bs.append(spearmanr(a[i], b[i]).statistic)
    perm = np.array([spearmanr(a, rng.permutation(b)).statistic for _ in range(B)])
    return dict(rho=float(rho), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                perm_p=float((np.sum(np.abs(perm) >= abs(rho)) + 1) / (B + 1)), n=len(a))


def main():
    rng = np.random.default_rng(0)
    out = {}
    for ds in ("ucf", "xd", "sh"):
        rows = table(ds)
        res = dict(detectors=rows)
        if len(rows) >= 4:
            for x, y in (("micro", "within"), ("micro", "macro"), ("micro", "evmap"), ("within", "macro"), ("within", "evmap")):
                res[f"{x}_vs_{y}"] = corr([r[x] for r in rows], [r[y] for r in rows], rng)
                # robustness: leave-one-detector-out range, and without RefineVAD† (one failed XD seed)
                loo = {}
                for i, r in enumerate(rows):
                    rest = [q for j, q in enumerate(rows) if j != i]
                    loo[r["key"]] = float(spearmanr([q[x] for q in rest], [q[y] for q in rest]).statistic)
                res[f"{x}_vs_{y}"]["loo"] = loo
                res[f"{x}_vs_{y}"]["loo_range"] = [min(loo.values()), max(loo.values())]
                if "refinevad" in loo:
                    res[f"{x}_vs_{y}"]["wo_refinevad"] = loo["refinevad"]
                vis = [q for q in rows if q["group"] == "V" and q["key"] != "refinevad"]
                if len(vis) >= 4:
                    res[f"{x}_vs_{y}"]["visual_wo_refinevad"] = dict(
                        rho=float(spearmanr([q[x] for q in vis], [q[y] for q in vis]).statistic), n=len(vis))
        out[ds] = res
        print(ds, len(rows), {k: (round(v["rho"], 2), [round(c, 2) for c in v["ci"]], round(v["perm_p"], 3))
                              for k, v in res.items() if k != "detectors"})
    write_json(ROOT / "results/analysis/rank_corr.json", out)


if __name__ == "__main__":
    main()
