"""Standardised I/O for the toolkit.

GT file   : data/annotations/<ds>/test_gt.npz  -> keys = video names, values = uint8 frame GT;
            plus `__meta__` json (fps, snippet_len, classes).
Score file: results/<exp>/scores_<ds>.npz      -> keys = video names, values = float32 snippet
            (or frame) scores; `__meta__` json with {"resolution": "snippet"|"frame",
            "snippet_len": 16}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import Video

__all__ = ["upsample", "save_scores", "load_scores", "load_gt", "save_gt", "build_videos"]


def upsample(snippet_scores: np.ndarray, n_frames: int, snippet_len: int = 16) -> np.ndarray:
    """Repeat each snippet score `snippet_len` times (standard WS-VAD protocol), then truncate
    or pad with the last value to exactly n_frames."""
    s = np.repeat(np.asarray(snippet_scores, np.float64).ravel(), snippet_len)
    if s.size >= n_frames:
        return s[:n_frames]
    pad = s[-1] if s.size else 0.0
    return np.concatenate([s, np.full(n_frames - s.size, pad)])


def _write_npz(path, arrays: dict, meta: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, __meta__=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)


def save_scores(path, scores: dict, resolution="snippet", snippet_len=16, **meta):
    meta = dict(resolution=resolution, snippet_len=snippet_len, **meta)
    _write_npz(path, {k: np.asarray(v, np.float32) for k, v in scores.items()}, meta)


def load_scores(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    return {k: z[k] for k in z.files if k != "__meta__"}, meta


def save_gt(path, gts: dict, **meta):
    _write_npz(path, {k: np.asarray(v, np.uint8) for k, v in gts.items()}, meta)


def load_gt(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    return {k: z[k] for k in z.files if k != "__meta__"}, meta


def build_videos(scores: dict, score_meta: dict, gts: dict, gt_meta: dict, order=None):
    """Pair scores with GT -> list[Video]. Raises if any GT video lacks scores."""
    order = order or gt_meta.get("order") or sorted(gts)
    fps = gt_meta.get("fps", 30.0)
    classes = gt_meta.get("classes", {})
    vids = []
    missing = [k for k in order if k not in scores]
    if missing:
        raise KeyError(f"{len(missing)} videos without scores, e.g. {missing[:3]}")
    for k in order:
        g = gts[k]
        s = scores[k]
        res = score_meta.get("resolution", "snippet")
        if res == "snippet":
            s = upsample(s, g.size, score_meta.get("snippet_len", 16))
        elif res == "frame_lenient":   # released frame-level outputs on a slightly different frame axis
            s = upsample(s, g.size, 1)
        elif s.size != g.size:
            raise ValueError(f"{k}: frame scores {s.size} vs gt {g.size}")
        f = fps[k] if isinstance(fps, dict) else fps
        vids.append(Video(k, s, g, fps=f, cls=classes.get(k, "")))
    return vids
