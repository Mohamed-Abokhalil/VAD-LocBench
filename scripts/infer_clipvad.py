"""Score test videos with a VadCLIP-family checkpoint (VadCLIP, DSANet) using the official
inference logic (256-snippet chunks, padding mask, prob1 = sigmoid(binary head),
prob2 = 1 - P(normal) of the text-alignment head). Writes standardized score files.

python scripts/infer_clipvad.py --method vadclip --ds ucf --ckpt <path> --exp <exp_id>
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True
from vadlf.utils import read_split, feat_path  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402

LABEL_MAPS = {
    "ucf": {'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson', 'Assault': 'Assault',
            'Burglary': 'Burglary', 'Explosion': 'Explosion', 'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents',
            'Robbery': 'Robbery', 'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing',
            'Vandalism': 'Vandalism'},
    "xd": {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident',
           'G': 'explosion'},
}
# label map used by the official TRAINING scripts (and their in-training test calls)
LABEL_MAPS_TRAIN = {
    "ucf": {'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault',
            'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents',
            'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing',
            'Vandalism': 'vandalism'},
    "xd": LABEL_MAPS["xd"],
}


def split_feat(feat, maxlen, pad_fn):
    T = feat.shape[0]
    if T < maxlen:
        return pad_fn(feat, maxlen)[None], [T]
    n = T // maxlen + 1
    chunks, lens = [], []
    for i in range(n):
        c = feat[i * maxlen:(i + 1) * maxlen]
        lens.append(c.shape[0])
        chunks.append(pad_fn(c, maxlen) if c.shape[0] < maxlen else c)
    return np.stack(chunks), lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["vadclip", "dsanet"])
    ap.add_argument("--ds", required=True, choices=["ucf", "xd"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--crop", type=int, default=None, help="test crop; default = official protocol crop")
    ap.add_argument("--label-style", default="test", choices=["test", "train"])
    ap.add_argument("--tgt", default=None, help="score the test set of another dataset (cross-dataset transfer)")
    a = ap.parse_args()

    src = ROOT / f"third_party/{'VadCLIP' if a.method == 'vadclip' else 'DSANet'}/src"
    sys.path.insert(0, str(src))
    opt = importlib.import_module(f"{a.ds}_option")
    args = opt.parser.parse_args([])
    tools = importlib.import_module("utils.tools")
    model_mod = importlib.import_module("model")
    device = "cuda"
    lm = (LABEL_MAPS if a.label_style == 'test' else LABEL_MAPS_TRAIN)[a.ds]
    prompt_text = tools.get_prompt_text(lm)
    if a.method == "vadclip":
        model = model_mod.CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                                  args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device)
    else:
        model = model_mod.DSANet(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                                 args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, args, device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device))
    model.to(device).eval()
    maxlen = args.visual_length

    tgt = a.tgt or a.ds
    rows = read_split(tgt, "test")
    p1, p2 = {}, {}
    with torch.no_grad():
        for r in rows:
            feat = np.load(feat_path(tgt, "clip", "test", r["video"]))
            crop = int(r["crop_test"]) if a.crop is None else a.crop
            f = feat[:, crop, :].astype(np.float32)
            T = f.shape[0]
            x, lens = split_feat(f, maxlen, tools.pad)
            x = torch.from_numpy(x).to(device)
            lengths = torch.tensor(lens, dtype=torch.int64)
            mask = tools.get_batch_mask(lengths, maxlen).to(device)
            if a.method == "vadclip":
                _, l1, l2 = model(x, mask, prompt_text, lengths)
                l1 = l1.reshape(-1, l1.shape[-1])[:T]; l2 = l2.reshape(-1, l2.shape[-1])[:T]
                s2 = 1 - l2.softmax(-1)[:, 0]
            else:
                out = model(x, mask, prompt_text, lengths, args.DNP_use)
                l1, l2 = out[1], out[2]
                l1 = l1.reshape(-1, l1.shape[-1])[:T]; l2 = l2.reshape(-1, l2.shape[-1])[:T]
                tst = importlib.import_module(f"{a.ds}_test")
                s2 = 1 - tst.refine_scores_hierarchical(l1, l2, args.temp)[:, 0]
            p1[r["video"]] = torch.sigmoid(l1.squeeze(-1)).cpu().numpy()
            p2[r["video"]] = s2.cpu().numpy()
    out = ROOT / f"results/{a.exp}"
    meta = dict(method=a.method, ckpt=a.ckpt, ds=a.ds)
    save_scores(out / f"scores_{tgt}.npz", p1, head="prob1(binary)", **meta)
    save_scores(out / f"scores_{tgt}_head2.npz", p2, head="prob2(align)", **meta)
    print("saved", out)


if __name__ == "__main__":
    main()
