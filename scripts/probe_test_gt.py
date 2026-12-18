"""Training-free within-video probes on the OFFICIAL TEST ground truth of UCF-Crime, XD-Violence and
ShanghaiTech. Post-freeze test-set ANALYSIS (no model selection; the configuration was frozen beforehand).

Signals per test snippet (CLIP ViT-B/16, crop 0):
  knn1 / knn10 : novelty = 1 - cos-sim to the 1 / mean of 10 nearest snippets of NORMAL training videos (every 2nd snippet)
  self_sal     : within-video saliency = 1 - cos-sim to the video's own mean feature
  local_sal    : 1 - cos-sim to the mean of a +-16-snippet local window (excluding nothing; temporal context)
  zs           : CLIP zero-shot  max_c cos(x, text_c) - cos(x, text_normal)
Writes results/probe_test/<ds>_signals.json (full toolkit metrics incl. 1000x video bootstrap CI) and the score files.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "third_party/VadCLIP/src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True
from vadlf.utils import read_split, feat_path, write_json  # noqa
from vadlf.eval.io import save_scores  # noqa
from eval_scores import eval_file  # noqa

CLASSES = {
    "ucf": ["abuse", "arrest", "arson", "assault", "burglary", "explosion", "fighting", "road accident", "robbery",
            "shooting", "shoplifting", "stealing", "vandalism"],
    "xd": ["fighting", "shooting", "riot", "abuse", "car accident", "explosion"],
    "sh": ["fighting", "chasing", "robbery", "a person throwing an object", "a person riding a bicycle on a walkway",
           "a vehicle driving on a walkway", "a person jumping", "a person falling", "skateboarding"],
}
KEYS = ["micro_auroc", "micro_ap", "within_auroc", "cross_auroc", "macro_auroc", "event_map_avg", "n_mixed_videos", "within_auroc_ci_lo", "within_auroc_ci_hi",
        "macro_auroc_ci_lo", "macro_auroc_ci_hi"]


def main(ds, dev="cuda"):
    bank = []
    for r in read_split(ds, "train"):
        if int(r["label"]) == 0:
            f = np.load(feat_path(ds, "clip", "train", r["video"]), mmap_mode="r")
            bank.append(np.asarray(f[::2, 0], np.float32))
    bank = F.normalize(torch.from_numpy(np.concatenate(bank)).to(dev).half(), dim=-1)
    print(ds, "bank", tuple(bank.shape), flush=True)
    import clip
    model, _ = clip.load("ViT-B/16", dev)
    with torch.no_grad():
        tok = clip.tokenize([f"a video frame of {c}" for c in CLASSES[ds]] + ["a video frame of a normal scene"]).to(dev)
        tf = F.normalize(model.encode_text(model.token_embedding(tok), tok).float(), dim=-1)
    sig = {k: {} for k in ("knn1", "knn10", "self_sal", "local_sal", "zs")}
    for r in read_split(ds, "test"):
        x = torch.from_numpy(np.asarray(np.load(feat_path(ds, "clip", "test", r["video"]))[:, 0], np.float32)).to(dev)
        xn = F.normalize(x, dim=-1)
        with torch.no_grad():
            s = torch.cat([torch.topk(c @ bank.T, 10, dim=-1).values.float() for c in torch.split(xn.half(), 512)])
            sig["knn1"][r["video"]] = (1 - s[:, 0]).cpu().numpy()
            sig["knn10"][r["video"]] = (1 - s.mean(1)).cpu().numpy()
            mu = F.normalize(xn.mean(0, keepdim=True), dim=-1)
            sig["self_sal"][r["video"]] = (1 - (xn * mu).sum(-1)).cpu().numpy()
            T = xn.shape[0]
            loc = F.avg_pool1d(xn.T[None], 33, 1, 16, count_include_pad=False)[0].T[:T]
            sig["local_sal"][r["video"]] = (1 - (xn * F.normalize(loc, dim=-1)).sum(-1)).cpu().numpy()
            zz = xn @ tf.T
            sig["zs"][r["video"]] = (zz[:, :-1].max(1).values - zz[:, -1]).cpu().numpy()
    out = {}
    od = ROOT / "results/probe_test"
    for k, d in sig.items():
        p = od / f"scores_{ds}_{k}.npz"
        save_scores(p, d, method=f"probe_{k}", ds=ds, note="training-free probe, post-freeze test analysis")
        m = eval_file(p, ds, n_boot=1000)
        out[k] = {x: m.get(x) for x in KEYS}
        print(ds, k, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in out[k].items()}, flush=True)
    write_json(od / f"{ds}_signals.json", out, note="post-freeze test-set analysis; not used for selection")


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["ucf", "xd", "sh"]:
        main(ds)
