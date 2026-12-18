"""Re-evaluate every restored score file of one dataset and compare the point metrics with the shipped results JSON.

python scripts/verify_release.py --ds xd [--tol 1e-6]

For each results/<run>/scores_<ds>*.npz listed in MANIFEST.csv, the matching metrics_*.json shipped in results/ is
compared with a fresh evaluation (no bootstrap; nothing is written to results/). Exit code 1 if any metric differs.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vadlf.eval import evaluate  # noqa: E402
from vadlf.eval.io import load_scores, load_gt, build_videos  # noqa: E402

KEYS = ("micro_auroc", "within_auroc", "cross_auroc", "macro_auroc", "micro_ap", "w", "event_map_avg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["ucf", "xd", "sh"])
    ap.add_argument("--manifest", default=None, help="MANIFEST.csv of the score archive (default: release_layout/)")
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    man = Path(a.manifest) if a.manifest else ROOT / "release_layout/MANIFEST.csv"
    rows = [r for r in csv.DictReader(open(man, encoding="utf-8")) if r["dataset"] == a.ds]
    gts, gm = load_gt(ROOT / f"data/annotations/{a.ds}/test_gt.npz")
    n = nmiss = nbad = 0
    worst = 0.0
    for r in rows:
        sp = ROOT / "results" / r["results_path"]
        mp = sp.with_name(sp.stem.replace("scores", "metrics") + ".json")
        if not (sp.exists() and mp.exists()):
            nmiss += 1
            continue
        ref = json.loads(mp.read_text(encoding="utf-8"))
        sc, sm = load_scores(sp)
        res = evaluate(build_videos(sc, sm, gts, gm), n_boot=0)
        for k in KEYS:
            if k in ref and k in res and ref[k] is not None and res[k] is not None:
                d = abs(float(ref[k]) - float(res[k]))
                worst = max(worst, d)
                if d > a.tol:
                    nbad += 1
                    print(f"DIFF {r['results_path']} {k}: shipped {ref[k]:.6f} vs recomputed {res[k]:.6f}")
        n += 1
    print(f"{a.ds}: {n} score files re-evaluated, {nmiss} without a shipped metrics file, "
          f"{nbad} metric differences > {a.tol}, max |diff| = {worst:.2e}")
    sys.exit(1 if (nbad or n == 0) else 0)


if __name__ == "__main__":
    main()
