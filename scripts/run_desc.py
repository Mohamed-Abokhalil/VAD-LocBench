"""Score UCF/XD test videos with the released DeSC checkpoints (official TTA ensemble logic from
third_party/DeSC/src/{ucf,xd}_test_tta.py, re-implemented on our standardized features; protocol crop as in
the official test lists: UCF crop 5, XD crop 0). Writes results/ckpt_desc/scores_<ds>{,_sens,_cons}.npz.
python scripts/run_desc.py --ds ucf
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True
from vadlf.utils import read_split, feat_path  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402
from eval_scores import eval_file  # noqa: E402

CK = ROOT / "data/raw/desc_ckpt"
FILES = {"ucf": ("11Vn3FE9kS3FK09HK2VOvE_Vxxi65HzgY.pth", "1F7Pa8-Nl0I47jHus_r4BJwS7b2HwLIrx.pth"),
         "xd": ("1O-_7LscNeYeJlLm-p8YmICq3LV_DELnJ.pth", "1R7X_LQUoqwgbIZAKUuoNEl1dRTk6zZGl.pth")}
LM = {"ucf": {'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson', 'Assault': 'Assault',
              'Burglary': 'Burglary', 'Explosion': 'Explosion', 'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents',
              'Robbery': 'Robbery', 'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing',
              'Vandalism': 'Vandalism'},
      "xd": {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident',
             'G': 'explosion'}}


def load(model, path):
    ck = torch.load(path, map_location="cuda")
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    r = model.load_state_dict(sd, strict=False)
    return len(r.missing_keys), len(r.unexpected_keys), r.missing_keys[:5]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True, choices=["ucf", "xd"])
    a = ap.parse_args()
    src = ROOT / "third_party/DeSC/src"
    sys.path.insert(0, str(src)); os.chdir(src)
    opt = importlib.import_module(f"{a.ds}_option").parser
    args = opt.parse_args([])
    from model_modular_corrected import CLIPVAD_Modular_Parallel as M1
    if a.ds == "xd":
        from model_multigmp import CLIPVAD as M2      # official xd_test_tta.py uses model_multigmp
    else:
        from model_gmp import CLIPVAD as M2
    from utils.tools import get_batch_mask, get_prompt_text
    dev = "cuda"
    m1 = M1(num_class=args.classes_num, embed_dim=args.embed_dim, visual_length=args.visual_length,
            visual_width=args.visual_width, prompt_prefix=args.prompt_prefix, prompt_postfix=args.prompt_postfix,
            device=dev, tcn_levels=args.tcn_levels, tcn_kernel_size=args.tcn_kernel_size, gt_layers=args.graph_layers,
            gt_heads=args.graph_head).to(dev).eval()
    m2 = M2(num_class=args.classes_num, embed_dim=args.embed_dim, visual_length=args.visual_length,
            visual_width=args.visual_width, visual_head=args.visual_head, visual_layers=args.visual_layers,
            attn_window=args.attn_window, prompt_prefix=args.prompt_prefix, prompt_postfix=args.prompt_postfix,
            device=dev).to(dev).eval()
    info = [load(m1, CK / FILES[a.ds][0]), load(m2, CK / FILES[a.ds][1])]
    print("load (missing, unexpected, examples):", info, flush=True)
    prompt = get_prompt_text(LM[a.ds])
    maxlen, stride = args.visual_length, 256
    s1d, s2d, sed = {}, {}, {}
    with torch.no_grad():
        for r in read_split(a.ds, "test"):
            f = np.load(feat_path(a.ds, "clip", "test", r["video"]))
            vis = torch.from_numpy(np.asarray(f[:, int(r["crop_test"])], np.float32)).to(dev)
            T = vis.shape[0]
            if a.ds == "xd":   # official XD TTA: resize whole video to maxlen, run once, resize scores back; head2 (alignment)
                vt = F.interpolate(vis.t()[None], size=maxlen, mode="linear", align_corners=True).permute(0, 2, 1)
                lens = torch.tensor([maxlen], device=dev, dtype=torch.int)
                mk = get_batch_mask(lens, maxlen)
                o1 = m1(vt, mk, prompt, lens); o2 = m2(vt, mk, prompt, lens)
                back = lambda x: F.interpolate(x.view(1, 1, -1), size=T, mode="linear", align_corners=True).view(-1).cpu().numpy()
                q1 = back(1.0 - F.softmax(o1[2], dim=-1)[0, :, 0]); q2 = back(1.0 - F.softmax(o2[2], dim=-1)[0, :, 0])
                s1d[r["video"]] = q1; s2d[r["video"]] = q2; sed[r["video"]] = (q1 + q2) / 2
                continue
            acc1 = torch.zeros(T, device=dev); acc2 = torch.zeros(T, device=dev); cnt = torch.zeros(T, device=dev)
            starts = [0] if T <= maxlen else list(range(0, T - maxlen, stride))
            if T > maxlen and (T - maxlen) not in starts:
                starts.append(T - maxlen)
            for st in starts:
                cl = min(T, maxlen)
                en = st + cl
                chunk = F.pad(vis[st:en], (0, 0, 0, maxlen - cl)).unsqueeze(0)
                lt = torch.tensor([cl], device=dev, dtype=torch.int)
                pm = get_batch_mask(lt, maxlen)
                p1 = torch.sigmoid(m1(chunk, pm, prompt, lt)[1].squeeze(0).squeeze(-1))[:cl]
                p2 = torch.sigmoid(m2(chunk, pm, prompt, lt)[1].squeeze(0).squeeze(-1))[:cl]
                acc1[st:en] += p1; acc2[st:en] += p2; cnt[st:en] += 1
            cnt[cnt == 0] = 1
            p1 = (acc1 / cnt).cpu().numpy(); p2 = (acc2 / cnt).cpu().numpy()
            s1d[r["video"]] = p1; s2d[r["video"]] = p2; sed[r["video"]] = (p1 + p2) / 2
    od = ROOT / "results/ckpt_desc"
    meta = dict(method="DeSC released (TTA ensemble)", load_info=str(info))
    save_scores(od / f"scores_{a.ds}.npz", sed, head="ensemble", **meta)
    save_scores(od / f"scores_{a.ds}_sens.npz", s1d, head="sensitivity", **meta)
    save_scores(od / f"scores_{a.ds}_cons.npz", s2d, head="consistency", **meta)
    r = eval_file(od / f"scores_{a.ds}.npz", a.ds, n_boot=1000)
    print({k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})


if __name__ == "__main__":
    main()
