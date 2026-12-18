"""Reproduce RTFM (official code + minimal patch, see third_party/RTFM/main_lf.py) on I3D features.
python scripts/run_rtfm.py --ds ucf|sh --seed 0
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from vadlf.utils import read_split, feat_path  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402
from eval_scores import eval_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True, choices=["ucf", "sh"]); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--n-boot", type=int, default=1000); ap.add_argument("--steps", type=int, default=15000)
a = ap.parse_args()
exp = f"base_rtfm_{a.ds}_i3d_s{a.seed}"
od = ROOT / "results" / exp; od.mkdir(parents=True, exist_ok=True)
rows = read_split(a.ds, "train")
abn = [r for r in rows if int(r["label"]) == 1]; nor = [r for r in rows if int(r["label"]) == 0]
lists = ROOT / "data/lists"; lists.mkdir(exist_ok=True)
tr = lists / f"rtfm_{a.ds}_train.list"
tr.write_text("".join(str(feat_path(a.ds, "i3d", "train", r["video"])) + "\n" for r in abn + nor))
te_rows = read_split(a.ds, "test")
te = lists / f"rtfm_{a.ds}_test.list"
te.write_text("".join(str(feat_path(a.ds, "i3d", "test", r["video"])) + "\n" for r in te_rows))
mp = od / "model.pkl"
src = ROOT / "third_party/RTFM"
env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
if not (od / "train_done").exists():
    cmd = [sys.executable, "main_lf.py", "--dataset", "shanghai" if a.ds == "sh" else "ucf",
           "--rgb-list", str(tr), "--test-rgb-list", str(te), "--n-abnormal", str(len(abn)), "--seed", str(a.seed),
           "--out", str(mp), "--max-epoch", str(a.steps), "--lr", f"[0.001]*{a.steps}"]
    with open(od / "train.log", "w") as f:
        r = subprocess.run(cmd, cwd=src, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"train failed: {od/'train.log'}")
    (od / "train_done").write_text("ok")
import types
sys.modules.setdefault("visdom", types.SimpleNamespace(Visdom=lambda *a, **k: None))
sys.path.insert(0, str(src)); sys.dont_write_bytecode = True
os.chdir(src)
from model import Model  # noqa: E402
model = Model(2048, 32).cuda(); model.load_state_dict(torch.load(mp)); model.eval()
scores = {}
with torch.no_grad():
    for r in te_rows:   # identical to official test_10crop.py
        f = np.asarray(np.load(feat_path(a.ds, "i3d", "test", r["video"])), np.float32)   # [T,10,2048]
        x = torch.from_numpy(f)[None].cuda().permute(0, 2, 1, 3)
        out = model(inputs=x)
        logits = torch.mean(torch.squeeze(out[6], 1), 0)
        scores[r["video"]] = logits.cpu().numpy().ravel()
save_scores(od / f"scores_{a.ds}.npz", scores, method="RTFM", seed=a.seed, bb="i3d", steps=a.steps)
res = eval_file(od / f"scores_{a.ds}.npz", a.ds, n_boot=a.n_boot)
print(exp, {k: round(res[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})
