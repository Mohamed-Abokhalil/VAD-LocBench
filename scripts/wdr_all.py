"""Within-video Dispersion Ratio (WDR, pre-registered) for every evaluated detector on every dataset, computed
on the test videos with VIDEO labels only, and its ability to predict test Within- / Macro-AUROC across detectors.
One entry per detector family (seed runs averaged), so that 5-seed families do not dominate the correlation.
Writes results/analysis/wdr_all.json
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.eval.io import load_scores, load_gt  # noqa
from vadlf.eval.metrics import wdr  # noqa
from vadlf.utils import write_json  # noqa


# Registry entries added after this analysis was run (Qwen3-VL-8B teacher); they are not part of it, so the results
# JSON is reproduced exactly from the released scores.
LATER = {"lfmil_T8b", "vadclip_T8b", "dsanet_T8b"}


def family(run):
    return re.sub(r"_s\d+$", "", run)


def files(ds):
    """Registry detectors (the paper's detector set) plus the training-free probes."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import registry as reg
    out = [str(f) for k in reg.R if k not in LATER for f in reg.files(k, ds)]
    out += glob.glob(str(ROOT / f"results/probe_test/scores_{ds}_*.npz"))
    return sorted(out)


def main(B=2000):
    res = {}
    rng = np.random.default_rng(0)
    for ds in ("ucf", "xd", "sh"):
        gts, gm = load_gt(ROOT / f"data/annotations/{ds}/test_gt.npz")
        labels = {k: int(g.any()) for k, g in gts.items()}
        fam = {}
        for f in files(ds):
            p = Path(f)
            run = p.parent.name if p.parent.name != "probe_test" else "probe_" + p.stem.replace(f"scores_{ds}_", "")
            mf = p.with_name(p.stem.replace("scores", "metrics") + ".json")
            if not mf.exists():
                continue
            m = json.loads(mf.read_text())
            sc, _ = load_scores(f)
            w = wdr(sc, labels)["wdr"]
            fam.setdefault(family(run), []).append(dict(run=run, wdr=w, within=m["within_auroc"], macro=m["macro_auroc"],
                                                         micro=m["micro_auroc"]))
        rows = [dict(family=k, n=len(v), **{x: float(np.mean([r[x] for r in v])) for x in ("wdr", "within", "macro", "micro")})
                for k, v in fam.items()]
        out = dict(n_families=len(rows), families=rows)
        a = np.array([r["wdr"] for r in rows])
        for tgt in ("within", "macro", "micro"):
            b = np.array([r[tgt] for r in rows])
            rho = spearmanr(a, b).statistic
            boots = []
            for _ in range(B):
                i = rng.integers(0, len(rows), len(rows))
                if len(set(i)) > 2:
                    boots.append(spearmanr(a[i], b[i]).statistic)
            perm = np.array([spearmanr(a, rng.permutation(b)).statistic for _ in range(B)])
            out[f"spearman_wdr_{tgt}"] = dict(rho=float(rho), ci=[float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
                                             perm_p=float((np.sum(np.abs(perm) >= abs(rho)) + 1) / (B + 1)),
                                             pearson=float(pearsonr(a, b).statistic))
        res[ds] = out
        print(ds, len(rows), {t: round(out[f"spearman_wdr_{t}"]["rho"], 3) for t in ("within", "macro", "micro")})
    # pooled across datasets (rank within dataset first is not needed for Spearman on raw values; report both)
    write_json(ROOT / "results/analysis/wdr_all.json", res, note="WDR on test with video labels only (pre-registered)")


if __name__ == "__main__":
    main()
