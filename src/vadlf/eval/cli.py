"""Command-line evaluation over a folder of score files.

    vadlf-eval --scores runs/ --gt data/annotations/ucf/test_gt.npz [--n-boot 1000] [--out leaderboard]

`--scores` may be one .npz file or a folder (searched recursively for *.npz). Every file is evaluated with the full
toolkit on the common frame axis of the GT file; per-file metrics are written next to each score file as
metrics_<stem>.json (unless --no-write) and a leaderboard (CSV + Markdown) is written to --out.{csv,md}.
File formats are documented in docs/TOOLKIT.md.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .api import evaluate
from .io import load_scores, load_gt, build_videos

COLS = [("micro_auroc", "Micro-AUROC"), ("micro_ap", "Micro-AP"), ("within_auroc", "Within"), ("cross_auroc", "Cross"),
        ("w", "w"), ("macro_auroc", "Macro"), ("r_mean_auroc", "R_mean"), ("shuf_drop_within_auroc", "ShufDrop"),
        ("event_map_avg", "ev-mAP"), ("frame_recall@fpr0.01", "Rec@1%FPR"), ("wdr", "WDR")]


def evaluate_file(path, gts, gm, n_boot=1000, write=True):
    sc, sm = load_scores(path)
    res = evaluate(build_videos(sc, sm, gts, gm), n_boot=n_boot)
    res["scores_file"] = str(path)
    if write:
        Path(path).with_name(Path(path).stem.replace("scores", "metrics") + ".json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vadlf-eval", description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", required=True, help="score .npz file or folder")
    ap.add_argument("--gt", required=True, help="GT .npz (vadlf format)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="leaderboard", help="output prefix for <out>.csv / <out>.md")
    ap.add_argument("--no-write", action="store_true", help="do not write per-file metrics json")
    a = ap.parse_args(argv)
    gts, gm = load_gt(a.gt)
    p = Path(a.scores)
    files = [p] if p.is_file() else sorted(p.rglob("*.npz"))
    rows = []
    for f in files:
        try:
            r = evaluate_file(f, gts, gm, a.n_boot, not a.no_write)
        except KeyError as e:   # score file for another dataset / missing videos
            print(f"skip {f}: {e}")
            continue
        rows.append(dict(name=str(f.relative_to(p) if p.is_dir() else f.name), **{k: r.get(k) for k, _ in COLS}))
        print(rows[-1]["name"], {k: round(rows[-1][k], 4) for k, _ in COLS if rows[-1][k] is not None})
    rows.sort(key=lambda r: -(r["macro_auroc"] or 0))
    with open(f"{a.out}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["name"] + [c for _, c in COLS])
        for r in rows:
            w.writerow([r["name"]] + [("" if r[k] is None else f"{100 * r[k]:.2f}" if k not in ("w",) else f"{100 * r[k]:.3f}") for k, _ in COLS])
    with open(f"{a.out}.md", "w") as fh:
        fh.write("| name | " + " | ".join(c for _, c in COLS) + " |\n|---|" + "---|" * len(COLS) + "\n")
        for r in rows:
            fh.write(f"| {r['name']} | " + " | ".join("" if r[k] is None else f"{100 * r[k]:.2f}" for k, _ in COLS) + " |\n")
    print(f"wrote {a.out}.csv / {a.out}.md ({len(rows)} files)")
    return 0


if __name__ == "__main__":
    main()
