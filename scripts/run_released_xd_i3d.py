"""Score XD-Violence test videos with released I3D checkpoints, replicating each repo's test-time logic.
BN-WVAD: third_party/BN-WVAD/ckpts/xd_best.pkl; input = the 5 crops of a video as a batch [5,T,1024]; output mean over crops.
python scripts/run_released_xd_i3d.py --method bnwvad
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True
from vadlf.utils import read_split, feat_path  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402
from eval_scores import eval_file  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--method", required=True, choices=["bnwvad", "pel4vad"])
a = ap.parse_args()
if a.method == "bnwvad":
    src = ROOT / "third_party/BN-WVAD"
    sys.path.insert(0, str(src)); os.chdir(src)
    sys.argv = [sys.argv[0]]
    from options import parse_args  # noqa: E402
    from models import WSAD  # noqa: E402
    args = parse_args()
    net = WSAD(args.len_feature, flag="Test", args=args).cuda()
    net.load_state_dict(torch.load(src / "ckpts/xd_best.pkl", map_location="cuda"))
    net.eval()
    scores = {}
    with torch.no_grad():
        for r in read_split("xd", "test"):
            f = np.load(feat_path("xd", "i3d", "test", r["video"])).astype(np.float32)   # [T,5,1024]
            x = torch.from_numpy(f.transpose(1, 0, 2)).cuda()
            res = net(x)
            scores[r["video"]] = res.cpu().numpy().mean(0).ravel()
    out = ROOT / "results/ckpt_bnwvad/scores_xd.npz"
    save_scores(out, scores, method="BN-WVAD released xd_best.pkl (I3D)")
    r = eval_file(out, "xd", n_boot=1000)
    print({k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})

if a.method == "pel4vad":
    src = ROOT / "third_party/PEL4VAD"
    sys.path.insert(0, str(src)); os.chdir(src)
    from configs import build_config  # noqa: E402
    from model import XModel  # noqa: E402
    from utils import fixed_smooth  # noqa: E402
    cfg = build_config("xd")
    net = XModel(cfg).cuda()
    st = torch.load(src / cfg.ckpt_path, map_location="cuda")
    net.load_state_dict(st if not isinstance(st, dict) or "state_dict" not in st else st["state_dict"], strict=False)
    net.eval()
    scores = {}
    with torch.no_grad():
        for r in read_split("xd", "test"):
            f = np.load(feat_path("xd", "i3d", "test", r["video"])).astype(np.float32)   # [T,5,1024]
            x = torch.from_numpy(f.transpose(1, 0, 2)).cuda()
            seq_len = torch.sum(torch.max(torch.abs(x), dim=2)[0] > 0, 1)
            logits, _ = net(x, seq_len)
            logits = torch.mean(logits, 0).squeeze(-1)
            T = len(logits)
            logits = fixed_smooth(logits, cfg.kappa)[:T] if cfg.smooth == "fixed" else logits
            scores[r["video"]] = logits.cpu().numpy().ravel()
    out = ROOT / "results/ckpt_pel4vad/scores_xd.npz"
    save_scores(out, scores, method="PEL4VAD released xd__8526.pkl (I3D), official fixed smoothing k=8")
    r = eval_file(out, "xd", n_boot=1000)
    print({k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})
