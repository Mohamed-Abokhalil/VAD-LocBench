"""Evaluate a standardized score file with the full toolkit.

python scripts/eval_scores.py --scores results/<exp>/scores_<ds>.npz --ds ucf [--n-boot 1000] [--theta 0.5]
Writes results/<exp>/metrics_<ds>[_tag].json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.eval import evaluate  # noqa: E402
from vadlf.eval.io import load_scores, load_gt, build_videos  # noqa: E402
from vadlf.utils import write_json  # noqa: E402


def eval_file(scores_path, ds, n_boot=1000, theta=None, out=None, gt_variant="test_gt", extra=None):
    sc, sm = load_scores(scores_path)
    gts, gm = load_gt(ROOT / f"data/annotations/{ds}/{gt_variant}.npz")
    vids = build_videos(sc, sm, gts, gm)
    res = evaluate(vids, n_boot=n_boot, theta=theta)
    res["dataset"] = ds
    res["scores_file"] = str(Path(scores_path).relative_to(ROOT)) if str(scores_path).startswith(str(ROOT)) else str(scores_path)
    res["score_meta"] = sm
    res["gt_variant"] = gt_variant
    if extra:
        res.update(extra)
    out = out or Path(scores_path).with_name(Path(scores_path).stem.replace("scores", "metrics") + ".json")
    write_json(out, res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--gt-variant", default="test_gt")
    a = ap.parse_args()
    r = eval_file(a.scores, a.ds, a.n_boot, a.theta, gt_variant=a.gt_variant)
    keys = ["micro_auroc", "micro_ap", "within_auroc", "cross_auroc", "w", "macro_auroc", "r_mean_auroc",
            "shuf_drop_micro_auroc", "shuf_drop_within_auroc", "event_map_avg", "frame_recall@fpr0.01", "eval_seconds"]
    print(json.dumps({k: r.get(k) for k in keys}, indent=1))
