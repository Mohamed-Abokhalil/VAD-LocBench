"""vadlf.eval — shortcut-aware evaluation toolkit for (weakly supervised) video anomaly detection.

Quick use:
    from vadlf.eval import evaluate, Video
    res = evaluate([Video(name, frame_scores, frame_gt, fps=30), ...])
"""
from .core import rle, weighted_U, weighted_auroc, weighted_ap
from .metrics import (Video, decompose_auroc, frame_metrics, video_mean_retention,
                      shuffle_test, video_constant_oracle, wdr)
from .events import event_map, event_table, f1_at_threshold, operating_points, whole_video_event_map
from .bootstrap import BootCache, bootstrap_ci, paired_bootstrap
from .api import evaluate

__all__ = [
    "rle", "weighted_U", "weighted_auroc", "weighted_ap", "Video", "decompose_auroc",
    "frame_metrics", "video_mean_retention", "shuffle_test", "video_constant_oracle",
    "event_map", "event_table", "f1_at_threshold", "operating_points", "BootCache",
    "bootstrap_ci", "paired_bootstrap", "evaluate",
]
