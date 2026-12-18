"""Training-free within-video signals, evaluated on the VALIDATION split only (UCF, caption-labelled val GT).
A: kNN distance of each snippet to a bank of NORMAL train_sub snippets (CLIP crop 0).
B: CLIP zero-shot: max_c cos(snippet, text_c) - cos(snippet, text_normal).
Writes results/dev_probe/ucf_val_signals.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "third_party/VadCLIP/src"))
sys.dont_write_bytecode = True
from vadlf.utils import read_split, feat_path  # noqa
from vadlf.eval import Video, frame_metrics  # noqa
from vadlf.eval.io import load_gt, upsample  # noqa

dev = "cuda"
bank = []
for r in read_split("ucf", "train_sub"):
    if int(r["label"]) == 0:
        f = np.load(feat_path("ucf", "clip", "train", r["video"]), mmap_mode="r")
        bank.append(np.asarray(f[::2, 0], np.float32))   # every 2nd snippet, crop 0
bank = torch.nn.functional.normalize(torch.from_numpy(np.concatenate(bank)).to(dev).half(), dim=-1)
print("bank", bank.shape)

import clip  # VadCLIP's bundled OpenAI CLIP copy
model, _ = clip.load("ViT-B/16", dev)
classes = ["abuse", "arrest", "arson", "assault", "burglary", "explosion", "fighting", "road accident", "robbery",
           "shooting", "shoplifting", "stealing", "vandalism"]
with torch.no_grad():
    tok = clip.tokenize([f"a video frame of {c}" for c in classes] + ["a video frame of a normal scene"]).to(dev)
    tf = torch.nn.functional.normalize(model.encode_text(model.token_embedding(tok), tok).float(), dim=-1)

gts, gm = load_gt(ROOT / "data/annotations/ucf/val_gt.npz")
sig = {"knn1": {}, "knn10": {}, "zs": {}, "zs_cls": {}}
cls_idx = {c: i for i, c in enumerate(["Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion", "Fighting",
                                       "RoadAccidents", "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism"])}
for r in read_split("ucf", "val"):
    f = torch.from_numpy(np.asarray(np.load(feat_path("ucf", "clip", "val", r["video"]))[:, 0], np.float32)).to(dev)
    fn = torch.nn.functional.normalize(f, dim=-1)
    with torch.no_grad():
        sims = []
        for c in torch.split(fn.half(), 512):
            sims.append(torch.topk(c @ bank.T, 10, dim=-1).values.float())
        s = torch.cat(sims)
        sig["knn1"][r["video"]] = (1 - s[:, 0]).cpu().numpy()
        sig["knn10"][r["video"]] = (1 - s.mean(1)).cpu().numpy()
        zz = fn @ tf.T
        sig["zs"][r["video"]] = (zz[:, :-1].max(1).values - zz[:, -1]).cpu().numpy()
        ci = cls_idx.get(r["cls"])   # oracle class only for analysis of anomalous videos
        sig["zs_cls"][r["video"]] = ((zz[:, ci] if ci is not None else zz[:, :-1].max(1).values) - zz[:, -1]).cpu().numpy()
out = {}
for k, d in sig.items():
    vids = [Video(n, upsample(d[n], g.size), g) for n, g in gts.items()]
    m = frame_metrics(vids)
    out[k] = {x: m[x] for x in ("within_auroc", "macro_auroc", "micro_auroc")}
    print(k, {x: round(v, 4) for x, v in out[k].items()})
(ROOT / "results/dev_probe").mkdir(parents=True, exist_ok=True)
(ROOT / "results/dev_probe/ucf_val_signals.json").write_text(json.dumps(out, indent=1))
