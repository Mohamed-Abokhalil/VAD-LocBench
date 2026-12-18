"""Re-evaluate every non-dev score file with the current toolkit (n_boot=1000). Skips files whose metrics
JSON is newer than both the score file and the toolkit source unless --force."""
import argparse, sys, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from eval_scores import eval_file
ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--filter", default="")
a = ap.parse_args()
tk = max(p.stat().st_mtime for p in (ROOT / "src/vadlf/eval").glob("*.py"))
for f in sorted(ROOT.glob("results/**/scores_*.npz")):
    rel = f.relative_to(ROOT / "results")
    if rel.parts[0] in ("dev",) or a.filter not in str(rel):
        continue
    m = f.with_name(f.stem.replace("scores", "metrics") + ".json")
    if not a.force and m.exists() and m.stat().st_mtime > max(f.stat().st_mtime, tk):
        continue
    ds = re.match(r"scores_([a-z]+)", f.stem).group(1)
    r = eval_file(f, ds, n_boot=a.n_boot)
    print(rel, round(r["micro_auroc"], 4), round(r["within_auroc"], 4), round(r["event_map_avg"], 4), flush=True)
