"""Frame-level metrics: Micro / Within / Cross / Macro AUROC & AP, and shortcut stress tests.

Input convention: a list of per-video dicts (see `Video`) holding frame-resolution scores and
binary GT of equal length. Snippet scores must be upsampled by the caller exactly as the
baseline does (usually np.repeat(score, 16)); see `vadlf.eval.io.upsample`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .core import rle, weighted_U, weighted_auroc, weighted_ap

__all__ = [
    "Video", "decompose_auroc", "frame_metrics", "video_mean_retention",
    "shuffle_test", "video_constant_oracle",
]


@dataclass
class Video:
    name: str
    scores: np.ndarray            # (n_frames,) float
    gt: np.ndarray                # (n_frames,) {0,1}
    fps: float = 30.0
    cls: str = ""                 # class name ("Normal" / "A" for normal videos)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.scores = np.asarray(self.scores, dtype=np.float64).ravel()
        self.gt = np.asarray(self.gt).ravel().astype(np.int8)
        if self.scores.shape != self.gt.shape:
            raise ValueError(f"{self.name}: scores {self.scores.shape} vs gt {self.gt.shape}")

    @property
    def is_anomalous(self) -> bool:
        return bool(self.gt.any())

    @property
    def is_mixed(self) -> bool:
        return bool(self.gt.any() and (self.gt == 0).any())


def _compress_all(videos, score_fn=None):
    S, Y, W, V = [], [], [], []
    for i, v in enumerate(videos):
        sc = v.scores if score_fn is None else score_fn(v)
        s, y, w = rle(sc, v.gt)
        S.append(s); Y.append(y); W.append(w); V.append(np.full(s.size, i, dtype=np.int32))
    return S, Y, W, V


def decompose_auroc(videos, score_fn=None) -> dict:
    """Micro = w * Within + (1 - w) * Cross, computed in closed form.

    Within pools all (anomalous, normal) frame pairs from the same video (pair-weighted);
    Cross pools all pairs from different videos.
    """
    S, Y, W, _ = _compress_all(videos, score_fn)
    U_tot, P, N = weighted_U(np.concatenate(S), np.concatenate(Y), np.concatenate(W))
    U_in, pairs_in = 0.0, 0.0
    for s, y, w in zip(S, Y, W):
        u, p, n = weighted_U(s, y, w)
        U_in += u
        pairs_in += p * n
    pairs_tot = P * N
    pairs_cross = pairs_tot - pairs_in
    micro = U_tot / pairs_tot if pairs_tot > 0 else float("nan")
    within = U_in / pairs_in if pairs_in > 0 else float("nan")
    cross = (U_tot - U_in) / pairs_cross if pairs_cross > 0 else float("nan")
    w_frac = pairs_in / pairs_tot if pairs_tot > 0 else float("nan")
    if pairs_in > 0 and pairs_cross > 0:
        recon = w_frac * within + (1 - w_frac) * cross
        assert abs(recon - micro) < 1e-6, (recon, micro)
    return dict(micro_auroc=micro, within_auroc=within, cross_auroc=cross, w=w_frac,
                pairs_total=pairs_tot, pairs_within=pairs_in, n_pos=P, n_neg=N)


def frame_metrics(videos, score_fn=None) -> dict:
    out = decompose_auroc(videos, score_fn)
    S, Y, W, _ = _compress_all(videos, score_fn)
    out["micro_ap"] = weighted_ap(np.concatenate(S), np.concatenate(Y), np.concatenate(W))
    # Macro over mixed-label videos
    aucs, aps = [], []
    for v, s, y, w in zip(videos, S, Y, W):
        if v.is_mixed:
            aucs.append(weighted_auroc(s, y, w))
            aps.append(weighted_ap(s, y, w))
    out["macro_auroc"] = float(np.mean(aucs)) if aucs else float("nan")
    out["macro_ap"] = float(np.mean(aps)) if aps else float("nan")
    out["n_mixed_videos"] = len(aucs)
    # anomalous-videos-only pooled (AUC_A / AP_A)
    idx = [i for i, v in enumerate(videos) if v.is_anomalous]
    if idx:
        s = np.concatenate([S[i] for i in idx]); y = np.concatenate([Y[i] for i in idx])
        w = np.concatenate([W[i] for i in idx])
        out["auc_a"] = weighted_auroc(s, y, w)
        out["ap_a"] = weighted_ap(s, y, w)
    out["pos_rate"] = out["n_pos"] / (out["n_pos"] + out["n_neg"])
    out["n_videos"] = len(videos)
    return out


def _video_mean(v: Video):
    return np.full_like(v.scores, v.scores.mean())


def video_mean_retention(videos, base: dict | None = None) -> dict:
    """R_mean = (Micro(s_bar) - 0.5) / (Micro(s) - 0.5); AP analogue relative to positive rate."""
    base = base or frame_metrics(videos)
    S, Y, W, _ = _compress_all(videos, _video_mean)
    s, y, w = np.concatenate(S), np.concatenate(Y), np.concatenate(W)
    auc_m = weighted_auroc(s, y, w)
    ap_m = weighted_ap(s, y, w)
    pi = base["pos_rate"]
    return dict(
        mean_micro_auroc=auc_m, mean_micro_ap=ap_m,
        r_mean_auroc=(auc_m - 0.5) / (base["micro_auroc"] - 0.5),
        r_mean_ap=(ap_m - pi) / (base["micro_ap"] - pi),
    )


def shuffle_test(videos, n_perm: int = 5, seed: int = 0, base: dict | None = None) -> dict:
    """Permute scores inside each video (destroys temporal localization, keeps video-level
    evidence). Reports metrics after shuffling and the drop relative to the original."""
    base = base or frame_metrics(videos)
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc")}
    for _ in range(n_perm):
        perms = {v.name: rng.permutation(v.scores.size) for v in videos}
        m = frame_metrics(videos, score_fn=lambda v: v.scores[perms[v.name]])
        for k in acc:
            acc[k].append(m[k])
    out = {}
    for k, vals in acc.items():
        out[f"shuf_{k}"] = float(np.mean(vals))
        out[f"shuf_drop_{k}"] = float(base[k] - np.mean(vals))
    return out


def video_constant_oracle(videos) -> dict:
    """Best pooled AUROC/AP achievable with ONE score per video. Ordering videos by their GT
    anomaly fraction p_v/(p_v+n_v) is optimal for AUROC (exchange argument)."""
    m = frame_metrics(videos, score_fn=lambda v: np.full(v.gt.size, v.gt.mean()))
    return dict(oracle_const_micro_auroc=m["micro_auroc"], oracle_const_micro_ap=m["micro_ap"])


def wdr(scores: dict, labels: dict) -> dict:
    """Within-video Dispersion Ratio (label-free given VIDEO labels; pre-registered).

    r(v,t) = global percentile rank of s(v,t) over all scored positions of all videos (monotone-invariant);
    D_w = mean over anomalous videos of SD_t r(v,t); D_b = SD over all videos of mean_t r(v,t);
    WDR = D_w / (D_w + D_b) in [0, 1]; a video-constant scorer has WDR = 0.
    `scores`: name -> 1-D array (snippet or frame scores); `labels`: name -> 0/1 video label.
    """
    names = [k for k in scores if k in labels]
    allv = np.concatenate([np.asarray(scores[k], np.float64).ravel() for k in names])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(len(allv))
    # average ranks over ties so that constant scorers get exactly zero spread
    sv = allv[order]
    _, start, cnt = np.unique(sv, return_index=True, return_counts=True)
    for s0, c in zip(start, cnt):
        if c > 1:
            ranks[order[s0:s0 + c]] = ranks[order[s0:s0 + c]].mean()
    ranks /= max(len(allv) - 1, 1)
    pos, out_r = 0, {}
    for k in names:
        n = np.asarray(scores[k]).size
        out_r[k] = ranks[pos:pos + n]; pos += n
    dw = float(np.mean([out_r[k].std() for k in names if int(labels[k]) == 1]))
    db = float(np.std([out_r[k].mean() for k in names]))
    return dict(wdr=dw / (dw + db) if dw + db > 0 else 0.0, wdr_within_sd=dw, wdr_between_sd=db)
