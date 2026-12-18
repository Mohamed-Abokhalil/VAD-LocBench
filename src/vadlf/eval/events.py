"""Event-level localization and operating-point metrics.

Fixed, documented event-construction procedure (used for every method identically):
  1. Global percentile-rank normalisation of all test frame scores (mid-rank / N, dataset-level,
     never per video, so it cannot inject video-level information). This makes every event metric
     invariant to any strictly monotone transform of the scores (calibration-free).
  2. Temporal smoothing: centred moving average over `smooth` frames (default 0 = none).
  3. Threshold sweep on the percentile scale, theta in THETAS = {0.50, 0.60, 0.70, 0.80, 0.85, 0.90,
     0.925, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.998}; for each theta, connected components of
     (s >= theta) become candidate events.
  4. Each candidate is scored by the mean percentile score inside it.
  5. Per-video NMS at tIoU 0.5 (keep the higher-scoring candidate).
  6. Detection mAP at tIoU in {0.1,...,0.5}: all candidates of all test videos (normal videos
     included -> they can only be false positives) ranked by score, greedy one-to-one matching
     to GT events of the same video, ActivityNet-style interpolated AP.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "runs", "tiou", "normalize_global", "smooth", "proposals", "event_map",
    "event_table", "event_map_from_table", "whole_video_event_map",
    "f1_at_threshold", "operating_points",
]

TIOUS = (0.1, 0.2, 0.3, 0.4, 0.5)
THETAS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.998)


def runs(mask: np.ndarray) -> np.ndarray:
    """Connected components of a boolean 1-D mask -> int array (K,2) of [start, end) frames."""
    m = np.asarray(mask, dtype=np.int8)
    if m.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    d = np.diff(np.concatenate([[0], m, [0]]))
    st = np.flatnonzero(d == 1)
    en = np.flatnonzero(d == -1)
    return np.stack([st, en], 1).astype(np.int64)


def tiou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise temporal IoU between intervals a (K,2) and b (M,2) -> (K,M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 2)
    inter = np.clip(np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    union = (a[:, None, 1] - a[:, None, 0]) + (b[None, :, 1] - b[None, :, 0]) - inter
    return inter / np.maximum(union, 1e-12)


def normalize_global(videos, kind: str = "rank"):
    """Dataset-level normalisation. 'rank': mid-rank percentile in (0,1) (default, monotone-invariant);
    'minmax': global min-max."""
    allv = np.concatenate([v.scores for v in videos])
    if kind == "minmax":
        lo, hi = float(allv.min()), float(allv.max())
        rng = hi - lo if hi > lo else 1.0
        return {v.name: (v.scores - lo) / rng for v in videos}
    from scipy.stats import rankdata
    pct = (rankdata(allv, method="average") - 0.5) / allv.size
    out, o = {}, 0
    for v in videos:
        out[v.name] = pct[o:o + v.scores.size]; o += v.scores.size
    return out


def whole_video_event_map(videos, tious=TIOUS) -> dict:
    """Stress test (cf. Song & Lee App. H): submit ONE interval [0,T) per video scored by its mean
    score. A localization-faithful detector's extracted events should beat this."""
    tab_s, tab_v, tab_tp, ngt = [], [], [], np.zeros(len(videos))
    for i, v in enumerate(videos):
        g = runs(v.gt == 1); ngt[i] = len(g)
        iou = tiou(np.array([[0, v.gt.size]]), g)[0] if len(g) else np.zeros(0)
        tab_s.append(v.scores.mean()); tab_v.append(i)
        tab_tp.append([bool(len(g)) and iou.max() >= t for t in tious])
    tab = dict(score=np.array(tab_s), vid=np.array(tab_v), tp=np.array(tab_tp, bool), n_gt=ngt, tious=tuple(tious))
    r = event_map_from_table(tab)
    return {"wholevideo_" + k: v for k, v in r.items() if k.startswith("event_map")}


def smooth(s: np.ndarray, k: int) -> np.ndarray:
    if k is None or k <= 1:
        return s
    k = int(k)
    pad = k // 2
    sp = np.pad(s, (pad, k - 1 - pad), mode="edge")
    c = np.cumsum(np.concatenate([[0.0], sp]))
    return (c[k:] - c[:-k]) / k


def _nms(props: np.ndarray, scores: np.ndarray, thr: float = 0.5):
    order = np.argsort(-scores, kind="mergesort")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        iou = tiou(props[i:i + 1], props[order[1:]])[0]
        order = order[1:][iou < thr]
    return props[keep], scores[keep]


PROP_SCORE = "oic"   # module default; 'mean' = mean inside, 'oic' = mean inside - mean of 25% flanks


def _prop_score(s, st, en, kind):
    inner = float(s[st:en].mean())
    if kind == "mean":
        return inner
    L = en - st
    fl = max(1, int(round(0.25 * L)))
    left = s[max(0, st - fl):st]; right = s[en:min(s.size, en + fl)]
    outer = np.concatenate([left, right])
    return inner - (float(outer.mean()) if outer.size else 0.0)


def proposals(s_norm: np.ndarray, smooth_k: int = 0, thetas=THETAS, nms_thr: float = 0.5, score=None):
    score = score or PROP_SCORE
    s = smooth(s_norm, smooth_k)
    P, S = [], []
    for th in thetas:
        r = runs(s >= th)
        for st, en in r:
            P.append((st, en)); S.append(_prop_score(s, st, en, score))
    if not P:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0)
    P = np.asarray(P, dtype=np.int64); S = np.asarray(S)
    # dedupe identical intervals
    _, ui = np.unique(P, axis=0, return_index=True)
    P, S = P[ui], S[ui]
    return _nms(P, S, nms_thr)


def _interp_ap(prec, rec):
    mprec = np.concatenate([[0.0], prec, [0.0]])
    mrec = np.concatenate([[0.0], rec, [1.0]])
    for i in range(len(mprec) - 2, -1, -1):
        mprec[i] = max(mprec[i], mprec[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1]) + 1
    return float(np.sum((mrec[idx] - mrec[idx - 1]) * mprec[idx]))


def event_table(videos, smooth_k: int = 0, tious=TIOUS, norm=None) -> dict:
    """Per-proposal scores and TP flags. Greedy matching only involves proposals and GT of the
    same video, so TP flags are fixed per video; this allows exact video-level bootstrap by
    re-weighting (see `event_map_from_table`)."""
    norm = norm or normalize_global(videos)
    sc_l, vid_l, tp_l, ngt = [], [], [], np.zeros(len(videos))
    for i, v in enumerate(videos):
        g = runs(v.gt == 1)
        ngt[i] = len(g)
        P, S = proposals(norm[v.name], smooth_k)
        if len(P) == 0:
            continue
        order = np.argsort(-S, kind="mergesort")
        P, S = P[order], S[order]
        flags = np.zeros((len(P), len(tious)), bool)
        if len(g):
            iou_all = tiou(P, g)
            for ti, t in enumerate(tious):
                used = np.zeros(len(g), bool)
                for k in range(len(P)):
                    iou = iou_all[k].copy(); iou[used] = -1
                    j = int(np.argmax(iou))
                    if iou[j] >= t:
                        flags[k, ti] = True; used[j] = True
        sc_l.append(S); vid_l.append(np.full(len(S), i)); tp_l.append(flags)
    if sc_l:
        sc, vid, tp = np.concatenate(sc_l), np.concatenate(vid_l), np.concatenate(tp_l)
    else:
        sc, vid, tp = np.zeros(0), np.zeros(0, int), np.zeros((0, len(tious)), bool)
    return dict(score=sc, vid=vid, tp=tp, n_gt=ngt, tious=tuple(tious))


def event_map_from_table(tab: dict, video_weights=None) -> dict:
    nv = len(tab["n_gt"])
    vw = np.ones(nv) if video_weights is None else np.asarray(video_weights, float)
    w = vw[tab["vid"]]
    n_gt = float(np.sum(tab["n_gt"] * vw))
    out = {"n_gt_events": n_gt, "n_proposals": float(w.sum())}
    if n_gt == 0:
        return out
    order = np.argsort(-tab["score"], kind="mergesort")
    w = w[order]
    aps = []
    for ti, t in enumerate(tab["tious"]):
        tp = tab["tp"][order, ti] * w
        fp = (~tab["tp"][order, ti]) * w
        ctp, cfp = np.cumsum(tp), np.cumsum(fp)
        keep = w > 0
        rec = ctp[keep] / n_gt
        prec = ctp[keep] / np.maximum(ctp[keep] + cfp[keep], 1e-12)
        ap = _interp_ap(prec, rec)
        out[f"event_map@{t}"] = ap
        aps.append(ap)
    out["event_map_avg"] = float(np.mean(aps))
    return out


def event_map(videos, smooth_k: int = 0, tious=TIOUS, norm=None) -> dict:
    return event_map_from_table(event_table(videos, smooth_k, tious, norm))


def f1_at_threshold(videos, theta: float, smooth_k: int = 0, tious=TIOUS, norm=None) -> dict:
    """Event precision/recall/F1 for events = components of (normalised score >= theta).
    theta must be chosen on validation data, never on test."""
    norm = norm or normalize_global(videos)
    out = {"theta": theta}
    for t in tious:
        tp = n_pred = n_gt = 0
        for v in videos:
            pred = runs(smooth(norm[v.name], smooth_k) >= theta)
            g = runs(v.gt == 1)
            n_pred += len(pred); n_gt += len(g)
            if len(pred) and len(g):
                iou = tiou(pred, g)
                used = np.zeros(len(g), bool)
                for r in np.argsort(-iou.max(1)):
                    row = iou[r].copy(); row[used] = -1
                    j = int(np.argmax(row))
                    if row[j] >= t:
                        used[j] = True; tp += 1
        p = tp / n_pred if n_pred else 0.0
        r = tp / n_gt if n_gt else 0.0
        out[f"f1@{t}"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
        out[f"prec@{t}"] = p; out[f"rec@{t}"] = r
    return out


def _thr_at_fpr(neg_scores: np.ndarray, alpha: float) -> float:
    """Smallest threshold tau such that FPR = mean(neg >= tau) <= alpha."""
    srt = np.sort(neg_scores)[::-1]
    k = int(np.floor(alpha * srt.size))  # allow at most k false positives
    if k >= srt.size:
        return -np.inf
    # alarms are s >= tau; choose tau just above the (k+1)-th largest negative
    return float(np.nextafter(srt[k], np.inf))


def operating_points(videos, fprs=(0.001, 0.01, 0.05), latency_fpr=0.01, recall_target=0.9) -> dict:
    s_all = np.concatenate([v.scores for v in videos])
    y_all = np.concatenate([v.gt for v in videos])
    neg = s_all[y_all == 0]; pos = s_all[y_all == 1]
    out = {}
    total_hours = sum(v.scores.size / v.fps for v in videos) / 3600.0
    gt_events = {v.name: runs(v.gt == 1) for v in videos}
    n_ev = sum(len(g) for g in gt_events.values())
    for a in fprs:
        tau = _thr_at_fpr(neg, a)
        out[f"frame_recall@fpr{a}"] = float((pos >= tau).mean()) if pos.size else float("nan")
        det = 0
        for v in videos:
            for st, en in gt_events[v.name]:
                det += bool((v.scores[st:en] >= tau).any())
        out[f"event_recall@fpr{a}"] = det / n_ev if n_ev else float("nan")
    # false alarms per hour at target frame recall
    if pos.size:
        tau90 = float(np.quantile(pos, 1 - recall_target, method="lower"))
        fa = 0
        for v in videos:
            for st, en in runs(v.scores >= tau90):
                if not v.gt[st:en].any():
                    fa += 1
        out[f"false_alarms_per_hour@recall{recall_target}"] = fa / total_hours
        out[f"frame_fpr@recall{recall_target}"] = float((neg >= tau90).mean())
    # latency at fixed FPR
    tau = _thr_at_fpr(neg, latency_fpr)
    lats = []
    for v in videos:
        for st, en in gt_events[v.name]:
            hit = np.flatnonzero(v.scores[st:en] >= tau)
            if hit.size:
                lats.append(hit[0] / v.fps)
    out[f"latency_mean_s@fpr{latency_fpr}"] = float(np.mean(lats)) if lats else float("nan")
    out[f"latency_median_s@fpr{latency_fpr}"] = float(np.median(lats)) if lats else float("nan")
    out[f"latency_detect_rate@fpr{latency_fpr}"] = len(lats) / n_ev if n_ev else float("nan")
    out["test_hours"] = total_hours
    return out
