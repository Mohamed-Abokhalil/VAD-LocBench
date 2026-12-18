"""Training cache: every TRAIN video (train_sub + val) pooled/padded to T=256 snippets exactly as
VadCLIP's `process_feat` (uniform average extraction if longer, zero-pad if shorter).

data/features/<ds>/<bb>/train_T256.f16.npy   memmap [N, C, 256, D]
data/features/<ds>/<bb>/train_T256_meta.json {videos, labels, cls, lengths, crops}
python -m vadlf.data.cache --ds ucf --bb clip
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from vadlf.utils import ROOT, read_split

TMAX = 256


def uniform_extract(feat, t_max, avg=True):
    """Identical to VadCLIP utils/tools.py uniform_extract (avg=True)."""
    new_feat = np.zeros((t_max,) + feat.shape[1:], dtype=np.float32)
    r = np.linspace(0, len(feat), t_max + 1, dtype=np.int32)
    for i in range(t_max):
        if r[i] != r[i + 1]:
            new_feat[i] = np.mean(feat[r[i]:r[i + 1]], 0) if avg else feat[r[i]]
        else:
            new_feat[i] = feat[r[i]]
    return new_feat


def build(ds, bb, tmax=TMAX):
    rows = read_split(ds, "train")
    d = ROOT / f"data/features/{ds}/{bb}"
    f0 = np.load(d / f"train/{rows[0]['video']}.npy", mmap_mode="r")
    C, D = f0.shape[1], f0.shape[2]
    out = d / f"train_T{tmax}.f16.npy"
    tmp = d / f"train_T{tmax}.tmp.npy"
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(rows), C, tmax, D))
    lengths = []
    for i, r in enumerate(rows):
        f = np.load(d / f"train/{r['video']}.npy").astype(np.float32)  # [T, C, D]
        T = f.shape[0]
        if T > tmax:
            g = uniform_extract(f, tmax); L = tmax
        else:
            g = np.zeros((tmax, C, D), np.float32); g[:T] = f; L = T
        mm[i] = np.transpose(g, (1, 0, 2)).astype(np.float16)
        lengths.append(L)
    mm.flush(); del mm
    tmp.replace(out)
    meta = dict(videos=[r["video"] for r in rows], labels=[int(r["label"]) for r in rows],
                cls=[r["cls"] for r in rows], lengths=lengths, n_snip=[int(r["n_snip"]) for r in rows],
                crops=C, dim=D, tmax=tmax)
    (d / f"train_T{tmax}_meta.json").write_text(json.dumps(meta))
    return out, meta["crops"], len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--bb", default="clip")
    a = ap.parse_args()
    print(build(a.ds, a.bb))
