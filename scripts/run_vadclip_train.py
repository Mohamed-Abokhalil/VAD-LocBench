"""Retrain VadCLIP (official code, minimally patched: no test-based selection, final iterate) and evaluate.
python scripts/run_vadclip_train.py --ds ucf --seed 0
"""
import argparse, subprocess, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args()
exp = f"base_vadclip_{a.ds}_s{a.seed}"
od = ROOT / "results" / exp; od.mkdir(parents=True, exist_ok=True)
mp = od / "model.pth"
env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
src = ROOT / "third_party/VadCLIP/src"
DATA_ROOT = Path(os.environ.get("VAD_DATA_ROOT", str(Path(__file__).resolve().parents[1] / "external")))
test_list = os.path.join(os.environ.get("VAD_DATA_ROOT", str(Path(__file__).resolve().parents[1] / "external")), "VadCLIP/list/") + ("ucf_CLIP_rgbtest.csv" if a.ds == "ucf" else "xd_CLIP_rgbtest.csv")


def resolved_train_list():
    """Train list with absolute feature paths: relative entries (external/...) are resolved against the data root."""
    import csv
    rows = list(csv.reader(open(ROOT / f"data/lists/vadclip_{a.ds}_train.csv", encoding="utf-8")))
    out = od / f"train_list_{a.ds}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(rows[0])
        for r in rows[1:]:
            q = r[0].replace("\\", "/")
            if q.startswith("external/"):
                q = str(Path(DATA_ROOT).resolve() / q[len("external/"):])
            w.writerow([q] + r[1:])
    return out


done = od / "train_done"
if not done.exists():
    cmd = [PY, f"{a.ds}_train_lf.py", "--seed", str(a.seed), "--train-list", str(resolved_train_list()),
           "--test-list", test_list, "--model-path", str(mp), "--checkpoint-path", str(od / "ckpt_unused.pth")]
    with open(od / "train.log", "w") as f:
        r = subprocess.run(cmd, cwd=src, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"train failed, see {od/'train.log'}")
    done.write_text("ok")
subprocess.run([PY, str(ROOT / "scripts/infer_clipvad.py"), "--method", "vadclip", "--ds", a.ds, "--ckpt", str(mp),
                "--exp", exp, "--label-style", "train"], env=env, check=True)
for h in ("", "_head2"):
    subprocess.run([PY, str(ROOT / "scripts/eval_scores.py"), "--scores", str(od / f"scores_{a.ds}{h}.npz"), "--ds", a.ds,
                    "--n-boot", str(a.n_boot)], env=env, check=True)
