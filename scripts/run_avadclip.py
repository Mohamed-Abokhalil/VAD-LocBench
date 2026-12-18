"""Score XD-Violence test videos with the RELEASED AVadCLIP audio-visual model (Wu et al., IEEE TMM;
third_party/AVadCLIP, model_xd_t.pth from the authors' Google Drive), replicating xd_test_t.py: CLIP crop 5 (official
test list) + Wav2CLIP audio features (authors' release), process_split into 256-snippet chunks with padding masks,
prob1 = sigmoid(binary head), prob2 = 1 - P(normal) of the text-aligned head. AP is reported on prob2 (official).
python scripts/run_avadclip.py
"""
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

AUD = ROOT / "data/raw/avadclip/wav2clip/XDTestWav2ClipFeatures"
MODEL = ROOT / "data/raw/avadclip/model/model_xd_t.pth"


def main():
    src = ROOT / "third_party/AVadCLIP/src"
    sys.path.insert(0, str(src)); os.chdir(src)
    import xd_option
    from model_t import AVADCLIP
    from utils.tools import get_batch_mask, get_prompt_text, process_split
    args = xd_option.parser.parse_args([])
    dev = "cuda"
    lm = {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'}
    prompt = get_prompt_text(lm)
    m = AVADCLIP(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers,
                 args.audio_length, args.audio_width, args.attn_window, args.prompt_prefix, args.prompt_postfix, dev)
    m.load_state_dict(torch.load(MODEL, map_location=dev)); m.to(dev).eval()
    maxlen = args.visual_length
    p1, p2, miss = {}, {}, []
    with torch.no_grad():
        for r in read_split("xd", "test"):
            ap = AUD / f"{r['video']}.npy"
            if not ap.exists():
                miss.append(r["video"]); continue
            v = np.asarray(np.load(feat_path("xd", "clip", "test", r["video"]))[:, 5], np.float32)
            a = np.load(ap).astype(np.float32)
            vx, length = process_split(v, maxlen)
            ax, _ = process_split(a, args.audio_length)
            vx = torch.from_numpy(np.asarray(vx, np.float32)); ax = torch.from_numpy(np.asarray(ax, np.float32))
            if length < maxlen:
                vx, ax = vx[None], ax[None]
            n = length // maxlen + 1
            lens, rem = [], length
            for j in range(n):
                if j == 0 and rem < maxlen:
                    lens.append(rem)
                elif rem > maxlen:
                    lens.append(maxlen); rem -= maxlen
                else:
                    lens.append(rem)
            lengths = torch.tensor(lens[:vx.shape[0]], dtype=torch.int64)
            mask = get_batch_mask(lengths, maxlen).to(dev)
            _, _, l1, l2, _ = m(vx.to(dev), ax.to(dev), mask, mask, prompt, lengths)
            l1 = l1.reshape(-1, l1.shape[-1])[:length]; l2 = l2.reshape(-1, l2.shape[-1])[:length]
            p1[r["video"]] = torch.sigmoid(l1.squeeze(-1)).cpu().numpy()
            p2[r["video"]] = (1 - l2.softmax(-1)[:, 0]).cpu().numpy()
    if miss:
        raise SystemExit(f"{len(miss)} videos without Wav2CLIP features, e.g. {miss[:3]}")
    out = ROOT / "results/ckpt_avadclip"
    meta = dict(method="AVadCLIP released model_xd_t.pth (CLIP crop 5 + Wav2CLIP)", modality="audio-visual")
    save_scores(out / "scores_xd.npz", p2, head="prob2(align)", **meta)
    save_scores(out / "scores_xd_head1.npz", p1, head="prob1(binary)", **meta)
    for h in ("", "_head1"):
        res = eval_file(out / f"scores_xd{h}.npz", "xd", n_boot=1000)
        print("avadclip", h or "head2", {k: round(res[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})


if __name__ == "__main__":
    main()
