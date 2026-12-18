"""One-call evaluation producing the full diagnostic metric set."""
from __future__ import annotations

import time

from .metrics import frame_metrics, video_mean_retention, shuffle_test, video_constant_oracle, wdr
from .events import event_map, f1_at_threshold, operating_points, normalize_global, whole_video_event_map
from .bootstrap import BootCache, bootstrap_ci

__all__ = ["evaluate"]


def evaluate(videos, n_boot: int = 1000, theta: float | None = None, smooth_k: int = 0,
             n_perm: int = 5, seed: int = 0, cache: BootCache | None = None) -> dict:
    t0 = time.time()
    out = frame_metrics(videos)
    out.update(video_mean_retention(videos, out))
    out.update(shuffle_test(videos, n_perm=n_perm, seed=seed, base=out))
    out.update(video_constant_oracle(videos))
    out.update(wdr({v.name: v.scores for v in videos}, {v.name: int(v.gt.any()) for v in videos}))
    norm = normalize_global(videos)
    out.update(event_map(videos, smooth_k=smooth_k, norm=norm))
    out.update(whole_video_event_map(videos))
    if theta is not None:
        out.update(f1_at_threshold(videos, theta, smooth_k=smooth_k, norm=norm))
    out.update(operating_points(videos))
    if n_boot:
        cache = cache or BootCache(videos, smooth_k=smooth_k)
        out.update(bootstrap_ci(cache, n_boot=n_boot, seed=seed))
    out["eval_seconds"] = time.time() - t0
    return {k: (float(v) if hasattr(v, "__float__") else v) for k, v in out.items()}
