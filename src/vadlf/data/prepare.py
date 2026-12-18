"""Build the standardised dataset format from read-only sources in external.

Outputs (all inside the project):
  data/features/<ds>/<backbone>/<split>/<video>.npy   float16, shape [T, crops, D]
  data/annotations/<ds>/{train,test}.csv              video,label,cls,n_snip (,crop_test)
  data/annotations/<ds>/test_gt.npz                   per-video frame GT, length n_snip*16
                                                       (the protocol-aligned GT used by
                                                       VadCLIP/RTFM; concatenation == legacy gt)
  data/annotations/<ds>/test_gt_raw.npz               (UCF, SH) GT at original frame count

Usage:  python -m vadlf.data.prepare --ds ucf|xd|sh [--skip-features]
"""
from __future__ import annotations

import os
import argparse
import csv
import json
import pickle
from collections import OrderedDict
from pathlib import Path

import numpy as np

PARENT = Path(os.environ.get("VAD_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "external")))
ROOT = Path(__file__).resolve().parents[3]
VADCLIP = PARENT / "VadCLIP"
RTFM = PARENT / "RTFM"
CLIPTSA = PARENT / "CLIP-TSA"
SNIP = 16


def _save_npz(path: Path, arrays: dict, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, __meta__=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def _read_vadclip_csv(path: Path):
    """Group VadCLIP csv rows (path,label) into OrderedDict video -> (cls, [crop paths])."""
    vids = OrderedDict()
    with open(path) as f:
        r = csv.reader(f); next(r)
        for p, lab in r:
            fname = p.replace("\\", "/").split("/")[-1]
            name, crop = fname[:-4].rsplit("__", 1)
            vids.setdefault(name, [lab, []])[1].append((int(crop), p))
    return vids


def _consolidate(name, crop_paths, out: Path, base: Path, skip: bool):
    """Stack crops -> [T, crops, D] float16. Returns T."""
    out_f = out / f"{name}.npy"
    if out_f.exists():
        return np.load(out_f, mmap_mode="r").shape[0]
    arrs = [np.load(base / p) for _, p in sorted(crop_paths)]
    T = arrs[0].shape[0]
    assert all(a.shape[0] == T for a in arrs), name
    if skip:
        return T
    a = np.stack(arrs, 1).astype(np.float16)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{name}.tmp.npy"
    np.save(tmp, a); tmp.replace(out_f)
    return T


def _fragments(tokens):
    vals = [int(x) for x in tokens]
    return [(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2) if vals[i] != -1 and vals[i + 1] != -1]


# ----------------------------------------------------------------------------------- UCF
def prep_ucf(skip_features=False):
    ann_dir = ROOT / "data/annotations/ucf"
    feat = ROOT / "data/features/ucf/clip"
    tr = _read_vadclip_csv(VADCLIP / "list/ucf_CLIP_rgb.csv")
    te = _read_vadclip_csv(VADCLIP / "list/ucf_CLIP_rgbtest.csv")
    # test csv lists only crop 5; gather all 10 crops from disk for the test videos
    rows_tr = []
    for name, (lab, cps) in tr.items():
        T = _consolidate(name, cps, feat / "train", VADCLIP, skip_features)
        rows_tr.append(dict(video=name, label=int(lab != "Normal"), cls=lab, n_snip=T))
    _write_csv(ann_dir / "train.csv", rows_tr)
    ann = {}
    for line in open(VADCLIP / "list/Temporal_Anomaly_Annotation.txt"):
        t = line.split()
        if t:
            ann[t[0]] = (t[1], _fragments(t[2:]))
    frames = pickle.load(open(PARENT / "datasets/UCF-Crime/frames.pkl", "rb"))
    rows_te, gts, gts_raw = [], {}, {}
    for name, (lab, cps) in te.items():
        p0 = Path(cps[0][1])
        all_cps = [(c, str(p0.parent / f"{name}__{c}.npy")) for c in range(10)]
        T = _consolidate(name, all_cps, feat / "test", VADCLIP, skip_features)
        g = np.zeros((T + 1) * SNIP, np.uint8)
        frags = ann[name][1] if (name in ann and "Normal" not in name) else []
        for a, b in frags:
            g[a:b] = 1
        gts[name] = g[:-SNIP]   # exactly VadCLIP make_gt_ucf.py
        nf = frames.get(name)
        if nf is not None:
            gr = np.zeros(nf, np.uint8)
            for a, b in frags:
                gr[a:min(b, nf)] = 1
            gts_raw[name] = gr
        rows_te.append(dict(video=name, label=int(lab != "Normal"), cls=lab, n_snip=T, crop_test=5))
    _write_csv(ann_dir / "test.csv", rows_te)
    meta = dict(fps=30.0, snippet_len=SNIP, order=list(gts), classes={r["video"]: r["cls"] for r in rows_te},
                source="VadCLIP Temporal_Anomaly_Annotation.txt; len = n_snip*16 (VadCLIP make_gt_ucf.py)")
    _save_npz(ann_dir / "test_gt.npz", gts, meta)
    meta_raw = dict(meta, order=list(gts_raw), source="official annotation; len = frames.pkl frame count")
    _save_npz(ann_dir / "test_gt_raw.npz", gts_raw, meta_raw)
    legacy = np.load(VADCLIP / "list/gt_ucf.npy")
    cat = np.concatenate([gts[k] for k in gts])
    return dict(n_train=len(rows_tr), n_train_abn=sum(r["label"] for r in rows_tr), n_test=len(rows_te),
                n_test_abn=sum(r["label"] for r in rows_te), test_frames=int(cat.size),
                legacy_frames=int(legacy.size), legacy_equal=bool(cat.size == legacy.size and np.array_equal(cat, legacy.astype(np.uint8))),
                n_raw=len(gts_raw), pos_rate=float(cat.mean()))


# ------------------------------------------------------------------------------------ XD
def prep_xd(skip_features=False):
    ann_dir = ROOT / "data/annotations/xd"
    feat = ROOT / "data/features/xd/clip"
    tr = _read_vadclip_csv(VADCLIP / "list/xd_CLIP_rgb.csv")
    te = _read_vadclip_csv(VADCLIP / "list/xd_CLIP_rgbtest.csv")
    rows_tr = []
    for name, (lab, cps) in tr.items():
        T = _consolidate(name, cps, feat / "train", VADCLIP, skip_features)
        rows_tr.append(dict(video=name, label=int(lab != "A"), cls=lab, n_snip=T))
    _write_csv(ann_dir / "train.csv", rows_tr)
    ann = {}
    for line in open(VADCLIP / "list/annotations.txt"):
        t = line.split()
        if t:
            ann[t[0][:-4] if t[0].endswith(".mp4") else t[0]] = [(int(t[i]), int(t[i + 1])) for i in range(1, len(t) - 1, 2)]
    rows_te, gts = [], {}
    tdir = VADCLIP / "data/XD-Violence/XDTestClipFeatures"
    for name, (lab, cps) in te.items():
        crops = sorted(int(p.stem.rsplit("__", 1)[1]) for p in tdir.glob(f"{glob_escape(name)}__*.npy"))
        all_cps = [(c, str(tdir.relative_to(VADCLIP) / f"{name}__{c}.npy")) for c in crops]
        T = _consolidate(name, all_cps, feat / "test", VADCLIP, skip_features)
        g = np.zeros((T + 1) * SNIP, np.uint8)
        if "label_A" not in name:
            for a, b in ann.get(name, []):
                g[a:b] = 1
        gts[name] = g[:-SNIP]   # exactly VadCLIP make_gt_xd.py
        rows_te.append(dict(video=name, label=int(lab != "A"), cls=lab, n_snip=T, crop_test=0))
    _write_csv(ann_dir / "test.csv", rows_te)
    meta = dict(fps=24.0, snippet_len=SNIP, order=list(gts), classes={r["video"]: r["cls"] for r in rows_te},
                source="VadCLIP annotations.txt; len = n_snip*16 (VadCLIP make_gt_xd.py)")
    _save_npz(ann_dir / "test_gt.npz", gts, meta)
    legacy = np.load(VADCLIP / "list/gt.npy")
    cat = np.concatenate([gts[k] for k in gts])
    return dict(n_train=len(rows_tr), n_train_abn=sum(r["label"] for r in rows_tr), n_test=len(rows_te),
                n_test_abn=sum(r["label"] for r in rows_te), test_frames=int(cat.size),
                legacy_frames=int(legacy.size), legacy_equal=bool(cat.size == legacy.size and np.array_equal(cat, legacy.astype(np.uint8))),
                pos_rate=float(cat.mean()))


def glob_escape(s: str) -> str:
    import glob
    return glob.escape(s)


# ------------------------------------------------------------------------------------ SH
def prep_sh(skip_features=False):
    ann_dir = ROOT / "data/annotations/sh"
    out = {}
    te_list = [Path(l.strip()).name.replace("_i3d.npy", "") for l in open(RTFM / "list/shanghai-i3d-test-10crop.list") if l.strip()]
    tr_list = [Path(l.strip()).name.replace("_i3d.npy", "") for l in open(RTFM / "list/shanghai-i3d-train-10crop.list") if l.strip()]
    gtp = pickle.load(open(PARENT / "datasets/ShanghaiTech/GT_anomaly.pkl", "rb"))
    masks = RTFM / "list/test_frame_mask"
    # CLIP features (CLIP-TSA, 1 crop) — index by name
    clip_idx = {p.stem: p for p in (CLIPTSA / "dataset/sh/features").rglob("*.npy")}
    rows = {"train": [], "test": []}
    gts, gts_raw, mism = {}, {}, []
    for split, lst in (("train", tr_list), ("test", te_list)):
        for idx, name in enumerate(lst):
            i3d = np.load(RTFM / f"SH_{split.capitalize()}_ten_crop_i3d/{name}_i3d.npy", mmap_mode="r")
            T = i3d.shape[0]
            if split == "train":
                abn = idx < 63      # RTFM dataset.py convention: first 63 train videos are abnormal
            else:
                abn = (masks / f"{name}.npy").exists() and bool(np.load(masks / f"{name}.npy").any())
            c = clip_idx.get(name)
            Tc = np.load(c, mmap_mode="r").shape[0] if c is not None else -1
            if Tc != T:
                mism.append((name, T, Tc))
            if not skip_features:
                for bb, arr in (("i3d", i3d), ("clip", None if c is None else np.load(c)[:, None, :])):
                    if arr is None:
                        continue
                    o = ROOT / f"data/features/sh/{bb}/{split}/{name}.npy"
                    if not o.exists():
                        o.parent.mkdir(parents=True, exist_ok=True)
                        tmp = o.with_name(o.stem + ".tmp.npy"); np.save(tmp, np.asarray(arr, np.float16)); tmp.replace(o)
            rows[split].append(dict(video=name, label=int(bool(abn)), cls="Anomaly" if abn else "Normal",
                                    n_snip=T, n_snip_clip=Tc))
            if split == "test":
                nf = T * SNIP
                if (masks / f"{name}.npy").exists():
                    m = np.load(masks / f"{name}.npy").astype(np.uint8)
                    gts_raw[name] = m.copy()
                    if m.size < nf:
                        m = np.concatenate([m, np.full(nf - m.size, m[-1], np.uint8)])
                    gts[name] = m[:nf]
                else:
                    gts[name] = np.zeros(nf, np.uint8)
    for s in rows:
        _write_csv(ann_dir / f"{s}.csv", rows[s])
    meta = dict(fps=24.0, snippet_len=SNIP, order=list(gts), classes={r["video"]: r["cls"] for r in rows["test"]},
                source="RTFM test_frame_mask; len = n_snip(I3D)*16, padded with last label (RTFM make_gt_sh.py)")
    _save_npz(ann_dir / "test_gt.npz", gts, meta)
    _save_npz(ann_dir / "test_gt_raw.npz", gts_raw, dict(meta, order=list(gts_raw), source="RTFM test_frame_mask raw length"))
    legacy = np.load(RTFM / "list/gt-sh.npy")
    cat = np.concatenate([gts[k] for k in gts])
    out.update(n_train=len(rows["train"]), n_train_abn=sum(r["label"] for r in rows["train"]),
               n_test=len(rows["test"]), n_test_abn=sum(r["label"] for r in rows["test"]),
               test_frames=int(cat.size), legacy_frames=int(legacy.size),
               legacy_equal=bool(cat.size == legacy.size and np.array_equal(cat, legacy.astype(np.uint8))),
               clip_len_mismatch=len(mism), clip_len_mismatch_examples=mism[:5], pos_rate=float(cat.mean()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["ucf", "xd", "sh"])
    ap.add_argument("--skip-features", action="store_true")
    a = ap.parse_args()
    res = {"ucf": prep_ucf, "xd": prep_xd, "sh": prep_sh}[a.ds](a.skip_features)
    print(json.dumps(res, indent=1, default=str))
    (ROOT / f"data/annotations/{a.ds}").mkdir(parents=True, exist_ok=True)
    (ROOT / f"data/annotations/{a.ds}/prepare_report.json").write_text(json.dumps(res, indent=1, default=str))


# ------------------------------------------------------------------- XD VGGish (audio)
def prep_xd_vggish():
    """Official XD-Violence V1.0 VGGish features (downloaded to data/raw/xd_vggish). Each file has
    T_clip or T_clip-1 steps; pad by repeating the last step to the CLIP snippet count."""
    src = ROOT / "data/raw/xd_vggish/extracted/vggish-features"
    stats = {"pad1": 0, "exact": 0, "other": []}
    for split in ("train", "test"):
        with open(ROOT / f"data/annotations/xd/{split}.csv") as f:
            rows = list(csv.DictReader(f))
        od = ROOT / f"data/features/xd/vggish/{split}"
        od.mkdir(parents=True, exist_ok=True)
        for r in rows:
            a = np.load(src / split / f"{r['video']}__vggish.npy").astype(np.float32)
            T = int(r["n_snip"])
            if a.shape[0] == T:
                stats["exact"] += 1
            elif a.shape[0] == T - 1:
                a = np.concatenate([a, a[-1:]]); stats["pad1"] += 1
            else:
                stats["other"].append((r["video"], a.shape[0], T))
                a = a[:T] if a.shape[0] > T else np.concatenate([a, np.repeat(a[-1:], T - a.shape[0], 0)])
            np.save(od / f"{r['video']}.npy", a[:, None, :].astype(np.float16))
    stats["n_other"] = len(stats["other"]); stats["other"] = stats["other"][:10]
    return stats


# --------------------------------------------------------------------- UCF I3D (RTFM)
def prep_ucf_i3d():
    """Official RTFM ten-crop I3D (ResNet50-I3D). Test: full length [T,10,2048] (HF mirror == local
    RTFM files, verified). Train: only the RTFM 32-segment version is complete -> [32,10,2048]."""
    src = ROOT / "data/raw/ucf_i3d_hf"
    st = {}
    for split in ("train", "test"):
        with open(ROOT / f"data/annotations/ucf/{split}.csv") as f:
            rows = list(csv.DictReader(f))
        od = ROOT / f"data/features/ucf/i3d/{split}"; od.mkdir(parents=True, exist_ok=True)
        n = 0
        for r in rows:
            o = od / f"{r['video']}.npy"
            if o.exists():
                n += 1; continue
            a = np.load(src / split / f"{r['video']}_i3d.npy")
            if split == "train":
                a = a.transpose(1, 0, 2)        # (10,32,D) -> (32,10,D)
            np.save(o, a.astype(np.float16)); n += 1
        st[split] = n
    return st


# ------------------------------------------------------------------ XD I3D RGB (official V1.0)
def prep_xd_i3d():
    """Official XD-Violence I3D RGB features (5 crops, 1024-d) read directly from the downloaded zip.
    Output [T,5,1024] f16; length differences vs the CLIP snippet count are recorded (scores are aligned to the
    common GT by truncate/pad at evaluation)."""
    import zipfile, io, collections
    z = zipfile.ZipFile(ROOT / "data/raw/xd_i3d/i3d-features.zip")
    names = collections.defaultdict(dict)
    for n in z.namelist():
        parts = n.split("/")
        if len(parts) == 3 and parts[1] in ("RGB", "RGBTest") and n.endswith(".npy"):
            vid, crop = parts[2][:-4].rsplit("__", 1)
            names[(parts[1], vid)][int(crop)] = n
    diffs = collections.Counter(); missing = []
    for split, sub in (("train", "RGB"), ("test", "RGBTest")):
        with open(ROOT / f"data/annotations/xd/{split}.csv") as f:
            rows = list(csv.DictReader(f))
        od = ROOT / f"data/features/xd/i3d/{split}"; od.mkdir(parents=True, exist_ok=True)
        for r in rows:
            o = od / f"{r['video']}.npy"
            crops = names.get((sub, r["video"]))
            if not crops:
                missing.append(r["video"]); continue
            if o.exists():
                continue
            arrs = [np.load(io.BytesIO(z.read(crops[c]))) for c in sorted(crops)]
            T = min(a.shape[0] for a in arrs)
            a = np.stack([x[:T] for x in arrs], 1).astype(np.float16)
            diffs[T - int(r["n_snip"])] += 1
            np.save(o, a)
    return dict(len_diff_vs_clip=dict(diffs.most_common(8)), missing=missing[:10], n_missing=len(missing))
