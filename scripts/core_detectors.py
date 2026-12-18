"""Detector set of the first benchmark round (method key -> display name, colour slot; exact run families) and the
collector of their metrics files. Used by scripts/analysis_extra.py for an early pooled-vs-per-video rank correlation
(results/analysis/rank_correlation.json). The paper reports the full re-benchmark version (scripts/rank_corr.py)."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# method key -> (display name, category, slot)
METHODS = {
    "base_videoclf": ("Video-level classifier", 0),
    "ckpt_vadclip": ("VadCLIP (released)", 1),
    "base_vadclip": ("VadCLIP (reproduced)", 1),
    "ckpt_dsanet": ("DSANet (released)", 2),
    "ckpt_urdmu": ("UR-DMU (released, I3D)", 6),
    "base_rtfm": ("RTFM (reproduced, I3D)", 4),
    "ckpt_desc": ("DeSC (released)", 3),
    "lf_m0_": ("LF-MIL (ours)", 5),
    "lf_m0i3d": ("LF-MIL (ours, I3D)", 5),
    "lf_m1_": ("LF-MIL+T (ours)", 5),
    "lf_m2_": ("LF-MIL+audio (ours)", 5),
}


def collect():
    rows = defaultdict(list)
    for f in ROOT.glob("results/*/metrics_*.json"):
        exp, tag = f.parent.name, f.stem.replace("metrics_", "")
        if tag.endswith("_mil") or tag.endswith("_loc"):
            continue
        ds = tag.split("_")[0]
        # primary head per released method (paper protocol): VadCLIP UCF head1, XD head2
        if exp == "ckpt_vadclip" and ((ds == "ucf" and tag != "ucf") or (ds == "xd" and tag != "xd_head2")):
            continue
        if tag.endswith("head2") and exp != "ckpt_vadclip":
            continue
        key = next((k for k in METHODS if exp.startswith(k)), None)
        if key is None:
            continue
        rows[(ds, key)].append(json.loads(f.read_text()))
    return rows
