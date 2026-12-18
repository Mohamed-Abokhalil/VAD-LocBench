"""Paired video-level bootstrap: ours (mean over seeds) vs a baseline, same resampled videos.
python scripts/significance.py --ds ucf --ours lf_m0_ucf --base ckpt_dsanet/scores_ucf.npz [--base ...]
Writes results/significance/<ours>_vs_<base>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.eval import BootCache  # noqa: E402
from vadlf.eval.io import load_scores, load_gt, build_videos  # noqa: E402
from vadlf.utils import write_json  # noqa: E402


def cache_for(path, ds):
    sc, sm = load_scores(path)
    gts, gm = load_gt(ROOT / f"data/annotations/{ds}/test_gt.npz")
    return BootCache(build_videos(sc, sm, gts, gm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True); ap.add_argument("--ours", required=True, help="exp prefix, seeds _s0.._s4")
    ap.add_argument("--base", nargs="+", required=True); ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--btag", default="", help="score-file tag for seed-family baselines")
    a = ap.parse_args()
    ours_files = sorted(ROOT.glob(f"results/{a.ours}_s*/scores_{a.ds}{a.tag}.npz"))
    ours = [cache_for(f, a.ds) for f in ours_files]
    n = len(ours[0].names)
    for b in a.base:
        bfiles = [ROOT / "results" / b] if b.endswith(".npz") else sorted(ROOT.glob(f"results/{b}_s*/scores_{a.ds}{a.btag}.npz"))
        bcs = [cache_for(f, a.ds) for f in bfiles]
        assert all(x.names == ours[0].names for x in bcs)

        class _Avg:   # seed family of the baseline: metric averaged over its seeds
            def stats(self, c):
                ss = [x.stats(c) for x in bcs]
                return {k: float(np.mean([q[k] for q in ss])) for k in ss[0]}
        bc = _Avg()
        rng = np.random.default_rng(0)
        obs = {k: np.mean([o.stats(np.ones(n))[k] for o in ours]) - bc.stats(np.ones(n))[k] for k in bc.stats(np.ones(n))}
        diffs = {k: [] for k in obs}
        for _ in range(a.n_boot):
            c = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            bs = bc.stats(c)
            os_ = [o.stats(c) for o in ours]
            for k in obs:
                diffs[k].append(np.mean([x[k] for x in os_]) - bs[k])
        res = {}
        for k, d in diffs.items():
            d = np.asarray(d, float)
            p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
            res[k] = dict(delta=float(obs[k]), ci_lo=float(np.quantile(d, 0.025)), ci_hi=float(np.quantile(d, 0.975)), p=float(min(1, p)))
        name = b.replace("/", "_").replace(".npz", "")
        write_json(ROOT / f"results/significance/{a.ours}{a.tag}_vs_{name}.json",
                   dict(ours=[str(f.relative_to(ROOT)) for f in ours_files], base=b, base_files=[str(f.relative_to(ROOT)) for f in bfiles],
                        n_seeds=len(ours), n_base_seeds=len(bfiles), n_boot=a.n_boot, results=res))
        print(b, {k: (round(v["delta"] * 100, 2), round(v["p"], 4)) for k, v in res.items()})


if __name__ == "__main__":
    main()
