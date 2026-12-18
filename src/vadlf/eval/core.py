"""Core weighted rank statistics for frame-level VAD evaluation.

All metrics operate on *run-length compressed* (score, label, weight) triplets so that a
snippet score repeated 16x costs one entry instead of 16.  AUROC uses the Mann-Whitney U
statistic with ties counted as 1/2; pair counts are closed-form (no pair enumeration).
"""
from __future__ import annotations

import numpy as np

__all__ = ["rle", "weighted_U", "weighted_auroc", "weighted_ap"]


def rle(scores: np.ndarray, labels: np.ndarray):
    """Compress consecutive identical (score, label) pairs.

    Returns (s, y, w) with w = run lengths (float64). Exact: any rank statistic computed on
    the compressed arrays with weights equals the one on the raw arrays.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(np.int8)
    if scores.shape != labels.shape:
        raise ValueError(f"shape mismatch {scores.shape} vs {labels.shape}")
    n = scores.size
    if n == 0:
        return scores, labels, np.zeros(0)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = (scores[1:] != scores[:-1]) | (labels[1:] != labels[:-1])
    starts = np.flatnonzero(change)
    w = np.diff(np.append(starts, n)).astype(np.float64)
    return scores[starts], labels[starts], w


def _group_ties(s, y, w):
    """Aggregate weights per unique score. Returns sorted unique scores, pos weight, neg weight."""
    order = np.argsort(s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    uniq, idx = np.unique(s, return_index=True)
    pos = np.add.reduceat(w * (y == 1), idx) if s.size else np.zeros(0)
    neg = np.add.reduceat(w * (y == 0), idx) if s.size else np.zeros(0)
    return uniq, pos, neg


def weighted_U(s, y, w=None):
    """Mann-Whitney U = #(pos > neg) + 0.5 #(pos == neg), weighted. Returns (U, P, N)."""
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y).astype(np.int8)
    w = np.ones_like(s) if w is None else np.asarray(w, dtype=np.float64)
    if s.size == 0:
        return 0.0, 0.0, 0.0
    _, pos, neg = _group_ties(s, y, w)
    neg_below = np.cumsum(neg) - neg
    U = float(np.sum(pos * neg_below) + 0.5 * np.sum(pos * neg))
    return U, float(pos.sum()), float(neg.sum())


def weighted_auroc(s, y, w=None):
    U, P, N = weighted_U(s, y, w)
    if P == 0 or N == 0:
        return float("nan")
    return U / (P * N)


def weighted_ap(s, y, w=None):
    """Average precision, identical to sklearn.metrics.average_precision_score (step-wise,
    ties grouped as one threshold), with sample weights."""
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y).astype(np.int8)
    w = np.ones_like(s) if w is None else np.asarray(w, dtype=np.float64)
    uniq, pos, neg = _group_ties(s, y, w)
    if pos.sum() == 0:
        return float("nan")
    # descending thresholds
    pos, neg = pos[::-1], neg[::-1]
    tp = np.cumsum(pos)
    fp = np.cumsum(neg)
    precision = tp / np.maximum(tp + fp, 1e-300)
    recall = tp / tp[-1]
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))
