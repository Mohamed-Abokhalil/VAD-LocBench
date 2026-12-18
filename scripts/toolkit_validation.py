"""Toolkit validation: pair fraction w and video-constant oracle per dataset / GT variant.

Compares against Song & Lee (arXiv 2608.21854): w = 0.388% UCF, 0.071% XD, 0.140% SH, 0.206% MSAD.
Writes results/toolkit_validation/w_<ds>_<variant>.json
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.eval import Video, decompose_auroc, video_constant_oracle  # noqa: E402
from vadlf.eval.io import load_gt  # noqa: E402

REPORTED = {"ucf": 0.388, "xd": 0.071, "sh": 0.140}


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def run(ds, variant):
    f = ROOT / f"data/annotations/{ds}/{'test_gt' if variant == 'aligned' else 'test_gt_raw'}.npz"
    if not f.exists():
        return None
    gts, meta = load_gt(f)
    vids = [Video(k, np.zeros(g.size), g) for k, g in gts.items()]
    d = decompose_auroc(vids)
    o = video_constant_oracle(vids)
    res = dict(dataset=ds, gt_variant=variant, n_videos=len(vids), n_frames=int(sum(g.size for g in gts.values())),
               n_pos=d["n_pos"], n_neg=d["n_neg"], w_percent=100 * d["w"], reported_w_percent=REPORTED.get(ds),
               n_mixed=sum(v.is_mixed for v in vids), n_anom=sum(v.is_anomalous for v in vids), **o,
               gt_source=meta.get("source"), git=git_hash(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = ROOT / f"results/toolkit_validation/w_{ds}_{variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["ucf", "xd", "sh"]:
        for var in ("aligned", "raw"):
            r = run(ds, var)
            if r:
                print(f"{ds:4s} {var:8s} w={r['w_percent']:.4f}% (reported {r['reported_w_percent']}%) "
                      f"oracle_const_micro_auroc={r['oracle_const_micro_auroc']:.4f} mixed={r['n_mixed']}/{r['n_anom']}")
