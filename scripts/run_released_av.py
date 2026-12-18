"""Score XD-Violence test videos with RELEASED audio-visual checkpoints, replicating each repo's test logic
(5 I3D crops as a batch, each concatenated with the video's VGGish features; sigmoid; mean over crops).
  hlnet   : Wu et al. ECCV'20 (third_party/XDVioDet, ckpt/wsanodet_mix2.pkl, offline head = logits)
  macil   : Yu et al. ACM MM'22 (third_party/MACIL_SD, ckpt/macil_sd.pkl, av_logits)
  hypervd : Peng et al. IJCAI'23 (third_party/HyperVD, ckpt/pretrained.pkl, frame_prob)
Features: project-standardized I3D [T,5,1024] and VGGish [T,1,128] on the common XD snippet axis.
python scripts/run_released_av.py --method hlnet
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

REPO = {"hlnet": "XDVioDet", "macil": "MACIL_SD", "hypervd": "HyperVD"}
CKPT = {"hlnet": "ckpt/wsanodet_mix2.pkl", "macil": "ckpt/macil_sd.pkl", "hypervd": "ckpt/pretrained.pkl"}


def load_av(video, split="test"):
    v = np.load(feat_path("xd", "i3d", split, video)).astype(np.float32)          # [T,5,1024]
    a = np.load(feat_path("xd", "vggish", split, video)).astype(np.float32)[:, 0]  # [T,128]
    T = min(len(v), len(a))
    return v[:T].transpose(1, 0, 2), a[:T]                                          # [5,T,1024], [T,128]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--method", required=True, choices=list(REPO))
    ap.add_argument("--no-audio", action="store_true", help="zero the audio stream (modality-ablation analysis)")
    a = ap.parse_args()
    src = ROOT / "third_party" / REPO[a.method]
    sys.path.insert(0, str(src)); os.chdir(src)
    argv0 = sys.argv; sys.argv = [argv0[0]]
    import option  # noqa
    args = option.parser.parse_args([])
    dev = "cuda"
    if a.method == "hlnet":
        from model import Model
        net = Model(args)
    elif a.method == "macil":
        from avce_network import AVCE_Model as Model
        net = Model(args)
    else:
        args.device = dev
        from model import Model
        net = Model(args)
    st = torch.load(src / CKPT[a.method], map_location="cpu")
    net.load_state_dict({k.replace("module.", ""): v for k, v in st.items()})
    net.to(dev).eval()
    scores = {}
    with torch.no_grad():
        for r in read_split("xd", "test"):
            v, au = load_av(r["video"])
            if a.no_audio:
                au = np.zeros_like(au)
            xv = torch.from_numpy(v).to(dev)
            xa = torch.from_numpy(np.repeat(au[None], 5, 0)).to(dev)
            if a.method == "hlnet":
                logits, _ = net(inputs=torch.cat([xv, xa], -1), seq_len=None)
                s = torch.sigmoid(logits.squeeze(-1)).mean(0)
            elif a.method == "macil":
                out = net(xa, xv, seq_len=None)
                s = torch.sigmoid(out[3].squeeze(-1)).mean(0)
            else:
                _, fp = net(torch.cat([xv, xa], -1), None)
                s = torch.sigmoid(fp.squeeze(-1)).mean(0)
            scores[r["video"]] = s.cpu().numpy().ravel()
    tag = "_noaudio" if a.no_audio else ""
    out = ROOT / f"results/ckpt_{a.method}/scores_xd{tag}.npz"
    save_scores(out, scores, method=f"{REPO[a.method]} released {CKPT[a.method]} (I3D+VGGish)", modality="audio-visual",
                audio_zeroed=bool(a.no_audio))
    r = eval_file(out, "xd", n_boot=1000)
    print(a.method, tag, {k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})


if __name__ == "__main__":
    main()
