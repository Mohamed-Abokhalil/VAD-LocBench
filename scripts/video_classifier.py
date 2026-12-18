"""Video-level classifier baseline (one constant score per video -> Within-AUROC = 50% by construction).
Follows Song & Lee (arXiv 2608.21854, App. C): mean-pooled features -> linear layer, BCE, Adam lr 1e-3,
batch 128, 2000 updates, final iterate, no validation/selection.

python scripts/video_classifier.py --ds ucf --bb clip --seed 0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from vadlf.utils import read_split, feat_path  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402
from eval_scores import eval_file  # noqa: E402


def pooled(ds, bb, split, crop_mode):
    X, y, names = [], [], []
    for r in read_split(ds, split):
        f = np.load(feat_path(ds, bb, split, r["video"]), mmap_mode="r")
        if crop_mode == "test" and "crop_test" in r and f.shape[1] > 1:
            v = np.asarray(f[:, int(r["crop_test"])], np.float32).mean(0)
        else:
            v = np.asarray(f, np.float32).mean((0, 1))
        X.append(v); y.append(int(r["label"])); names.append(r["video"])
    return np.stack(X), np.array(y), names


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True); ap.add_argument("--bb", default="clip")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    Xtr, ytr, _ = pooled(a.ds, a.bb, "train", "all")
    Xte, yte, names = pooled(a.ds, a.bb, "test", "test")
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr_t = torch.tensor((Xtr - mu) / sd); ytr_t = torch.tensor(ytr, dtype=torch.float32)
    lin = torch.nn.Linear(Xtr.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-3)
    for it in range(2000):
        idx = torch.from_numpy(rng.integers(0, len(Xtr), 128))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xtr_t[idx]).squeeze(-1), ytr_t[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = torch.sigmoid(lin(torch.tensor((Xte - mu) / sd)).squeeze(-1)).numpy()
    rows = {r["video"]: int(r["n_snip"]) for r in read_split(a.ds, "test")}
    scores = {n: np.full(rows[n], p[i], np.float32) for i, n in enumerate(names)}
    exp = f"base_videoclf_{a.ds}_{a.bb}_s{a.seed}"
    out = ROOT / "results" / exp / f"scores_{a.ds}.npz"
    save_scores(out, scores, method="video-level classifier (mean-pool linear)", seed=a.seed, bb=a.bb)
    r = eval_file(out, a.ds, n_boot=a.n_boot)
    print(exp, {k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})
