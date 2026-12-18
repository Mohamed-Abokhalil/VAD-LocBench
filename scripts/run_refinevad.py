"""Retrain RefineVAD (Lee et al., AAAI'26; official code third_party/RefineVAD, released ViT-L/14 visual+caption
features from HF JunheeLee/RefineVAD_Dataset) with the official loss/optimizer/schedule, but WITHOUT the official
test-set checkpoint selection and early stopping: we train the fixed 30 epochs and keep the final iterate.
Test scores = official predict_frames (snippet scores x16, Gaussian smoothing sigma=2), mapped to the common GT axis
(truncate / edge-pad; RefineVAD's features have their own snippet count).
python scripts/run_refinevad.py --ds ucf --seed 0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True
from vadlf.eval.io import save_scores, load_gt  # noqa: E402
from vadlf.utils import write_json  # noqa: E402
from eval_scores import eval_file  # noqa: E402

CFG = {"ucf": "ucf_crime", "xd": "xd_violence"}
DATA = {"ucf": "UCF_Crime", "xd": "XD_Violence"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True, choices=list(CFG))
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    exp = f"refine_{a.ds}_s{a.seed}"
    od = ROOT / "results" / exp
    if (od / f"metrics_{a.ds}.json").exists():
        print("done", exp); return
    src = ROOT / "third_party/RefineVAD"
    sys.path.insert(0, str(src)); os.chdir(src)
    cfg = json.loads((src / f"configs/{CFG[a.ds]}.json").read_text())
    cfg["data"]["base_root"] = str(ROOT / "data/raw/refinevad" / DATA[a.ds])
    cfg["training"]["random_seed"] = a.seed
    cfg["training"]["num_workers"] = 0
    tmp = ROOT / f"work_tmp/refine_{a.ds}_s{a.seed}.json"
    tmp.parent.mkdir(parents=True, exist_ok=True); tmp.write_text(json.dumps(cfg))
    from data import make_training_loaders
    from evaluate import load_test_entries, predict_frames
    from losses import compute_losses
    from model import RefineVAD
    from utils import initialize_weights, load_config, seed_everything
    from train import build_scheduler
    cfg, args = load_config(tmp)
    dev = "cuda"
    seed_everything(args.random_seed)
    loaders = make_training_loaders(args)
    input_dim = loaders.probe_input_dimension()
    model = RefineVAD(args, input_dim, train=True).to(dev)
    initialize_weights(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sch = build_scheduler(opt, cfg, loaders.scheduler_steps_per_epoch)
    t0 = time.time(); hist = []
    if (od / "model.pth").exists():   # resume: the fixed 30-epoch final iterate was already trained and saved
        model.load_state_dict(torch.load(od / "model.pth", map_location=dev))
        hist.append({"resumed_from_saved_final_iterate": True})
    else:
        model.train()
        for ep in range(args.max_epoch):   # fixed schedule, no test evaluation, no early stopping
            for (nf, _, ncat), (af, _, acat) in loaders:
                nf, af, ncat, acat = nf.to(dev), af.to(dev), ncat.to(dev), acat.to(dev)
                opt.zero_grad()
                ao = model(af, acat); no = model(nf, ncat)
                losses = compute_losses(cfg, ao, no, acat, ncat)
                losses["total"].backward(); opt.step(); sch.step()
            hist.append({"epoch": ep + 1, "loss": float(losses["total"].detach()), "train_mode": model.training})
            print(hist[-1], f"{time.time() - t0:.0f}s", flush=True)
            # Faithful to the official train.py: its per-epoch evaluate() calls model.eval() and training never switches
            # back to train mode, so from epoch 2 on the official recipe trains in eval mode (dropout off, BatchNorm with
            # running statistics). We reproduce that behaviour without evaluating on (or selecting by) the test set.
            model.eval()
        od.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), od / "model.pth")
    model.eval()   # official evaluate() switches to eval mode before predict_frames
    entries = load_test_entries(args)
    frames = predict_frames(model, entries, dev, cfg["evaluation"]["frames_per_segment"], cfg["evaluation"]["smoothing_sigma"])
    gts, _ = load_gt(ROOT / f"data/annotations/{a.ds}/test_gt.npz")
    sc, diffs = {}, []
    for e, f in zip(entries, frames):
        name = e.name.replace("_16frames.npy", "").replace(".npy", "")
        g = gts[name]
        diffs.append(f.size - g.size)
        sc[name] = f[:g.size] if f.size >= g.size else np.concatenate([f, np.repeat(f[-1:], g.size - f.size)])
    print("frame-length difference vs GT: median", np.median(diffs), "max |d|", np.abs(diffs).max())
    p = od / f"scores_{a.ds}.npz"
    save_scores(p, sc, resolution="frame", method="RefineVAD retrained (official loop incl. eval-mode training after epoch 1, final iterate, 30 ep)", seed=a.seed,
                note="official predict_frames (x16, gaussian sigma 2), truncated/padded to the common GT axis")
    write_json(od / "train_log.json", dict(history=hist, sec=time.time() - t0, len_diff_median=float(np.median(diffs)),
                                           len_diff_max=int(np.abs(diffs).max())), seed=a.seed)
    r = eval_file(p, a.ds, n_boot=a.n_boot)
    print(exp, {k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})


if __name__ == "__main__":
    main()
