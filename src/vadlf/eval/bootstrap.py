"""Video-level bootstrap CIs and paired bootstrap significance tests.

Resampling unit = test video (multinomial counts c_v). All statistics are re-computed exactly
by re-weighting pre-sorted, run-length compressed arrays, so 1000+ resamples are cheap.
"""
from __future__ import annotations

import numpy as np

from .core import rle, weighted_U, weighted_auroc
from .events import event_table, event_map_from_table

__all__ = ["BootCache", "bootstrap_ci", "paired_bootstrap"]

BOOT_KEYS = ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")


class BootCache:
    def __init__(self, videos, with_events: bool = True, smooth_k: int = 0):
        self.names = [v.name for v in videos]
        S, Y, W, V = [], [], [], []
        self.U = np.zeros(len(videos)); self.PN = np.zeros(len(videos))
        self.auc_v = np.full(len(videos), np.nan)
        for i, v in enumerate(videos):
            s, y, w = rle(v.scores, v.gt)
            S.append(s); Y.append(y); W.append(w); V.append(np.full(s.size, i))
            u, p, n = weighted_U(s, y, w)
            self.U[i] = u; self.PN[i] = p * n
            if p > 0 and n > 0:
                self.auc_v[i] = u / (p * n)
        s = np.concatenate(S); y = np.concatenate(Y); w = np.concatenate(W); vid = np.concatenate(V)
        o = np.argsort(s, kind="mergesort")
        self.s, self.y, self.w, self.vid = s[o], y[o], w[o], vid[o]
        _, self.gidx = np.unique(self.s, return_index=True)
        self.mixed = ~np.isnan(self.auc_v)
        self.tab = event_table(videos, smooth_k) if with_events else None

    def stats(self, c: np.ndarray) -> dict:
        ww = self.w * c[self.vid]
        pos = np.add.reduceat(ww * (self.y == 1), self.gidx)
        neg = np.add.reduceat(ww * (self.y == 0), self.gidx)
        P, N = pos.sum(), neg.sum()
        U = np.sum(pos * (np.cumsum(neg) - neg)) + 0.5 * np.sum(pos * neg)
        out = {"micro_auroc": U / (P * N) if P * N > 0 else np.nan}
        # AP (descending)
        pd_, nd = pos[::-1], neg[::-1]
        tp, fp = np.cumsum(pd_), np.cumsum(nd)
        if P > 0:
            prec = tp / np.maximum(tp + fp, 1e-300)
            rec = tp / P
            out["micro_ap"] = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
        else:
            out["micro_ap"] = np.nan
        pin = np.sum(c * self.PN)
        out["within_auroc"] = np.sum(c * self.U) / pin if pin > 0 else np.nan
        cm = c[self.mixed]
        out["macro_auroc"] = np.sum(cm * self.auc_v[self.mixed]) / cm.sum() if cm.sum() > 0 else np.nan
        if self.tab is not None:
            out["event_map_avg"] = event_map_from_table(self.tab, c).get("event_map_avg", np.nan)
        return out


def _counts(rng, n):
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)


def bootstrap_ci(cache: BootCache, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    n = len(cache.names)
    vals = {}
    for _ in range(n_boot):
        st = cache.stats(_counts(rng, n))
        for k, x in st.items():
            vals.setdefault(k, []).append(x)
    out = {}
    for k, xs in vals.items():
        xs = np.asarray(xs, float)
        out[f"{k}_ci_lo"] = float(np.nanquantile(xs, alpha / 2))
        out[f"{k}_ci_hi"] = float(np.nanquantile(xs, 1 - alpha / 2))
    return out


def paired_bootstrap(cache_a: BootCache, cache_b: BootCache, n_boot: int = 1000, seed: int = 0) -> dict:
    """Two-sided paired bootstrap p-value for metric(A) - metric(B) (same resampled videos)."""
    if cache_a.names != cache_b.names:
        raise ValueError("video lists differ / not aligned")
    rng = np.random.default_rng(seed)
    n = len(cache_a.names)
    obs_a = cache_a.stats(np.ones(n)); obs_b = cache_b.stats(np.ones(n))
    diffs = {}
    for _ in range(n_boot):
        c = _counts(rng, n)
        a, b = cache_a.stats(c), cache_b.stats(c)
        for k in a:
            if k in b:
                diffs.setdefault(k, []).append(a[k] - b[k])
    out = {}
    for k, d in diffs.items():
        d = np.asarray(d, float)
        d = d[~np.isnan(d)]
        p = 2 * min(np.mean(d <= 0), np.mean(d >= 0)) if d.size else np.nan
        out[k] = dict(delta=float(obs_a[k] - obs_b[k]), ci_lo=float(np.quantile(d, 0.025)),
                      ci_hi=float(np.quantile(d, 0.975)), p=float(min(1.0, p)))
    return out
