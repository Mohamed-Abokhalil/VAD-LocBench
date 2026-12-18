"""Inference cost of the test-time zero-shot VLM on UCF-Crime (from logs/vlm_ucf_test.out, one uninterrupted run on one
RTX 4090) vs. the LF-MIL head (results/efficiency/heads.json, one video-minute = 113 snippets per call).
Writes results/efficiency/vlm_testtime_cost.json"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(ROOT / "logs/vlm_ucf_test.out", encoding="utf-8") if l.startswith('{"video"')]
assert len(rows) == 290 and rows[-1]["done"] == 290
gt = np.load(ROOT / "data/annotations/ucf/test_gt.npz", allow_pickle=False)
meta = json.loads(str(gt["__meta__"]))
n_frames = sum(int(gt[k].size) for k in gt.files if k != "__meta__")
fps = meta.get("fps", 30.0)
video_sec = n_frames / (fps if isinstance(fps, (int, float)) else 30.0)
gpu_sec = rows[-1]["sec"]
eff = json.loads((ROOT / "results/efficiency/heads.json").read_text())
lf_ms_per_min = eff["lfmil"]["ms_per_call"]
out = dict(videos=len(rows), windows=int(sum(r["windows"] for r in rows)), gpu_seconds=gpu_sec,
           test_video_hours=video_sec / 3600, vlm_seconds_per_video_minute=gpu_sec / (video_sec / 60),
           lfmil_head_seconds_per_video_minute=lf_ms_per_min / 1000,
           ratio_vlm_over_lfmil_head=(gpu_sec / (video_sec / 60)) / (lf_ms_per_min / 1000),
           note="VLM time includes frame decoding/resizing; LF-MIL head time excludes CLIP feature extraction")
tm = json.loads((ROOT / "results/efficiency/timing.json").read_text())
e2e = tm["end_to_end_ms_per_video_minute_ours_tta10_excl_decoding"] / 1000
out.update(lfmil_tta10_end_to_end_seconds_per_video_minute=e2e,
           ratio_vlm_over_lfmil_end_to_end=out["vlm_seconds_per_video_minute"] / e2e,
           fusion_seconds_per_video_minute=out["vlm_seconds_per_video_minute"] + e2e,
           note2="end-to-end LF-MIL = CLIP ViT-B/16 features of 10 crops + 10-crop head, excluding video decoding "
                 "(results/efficiency/timing.json)")
(ROOT / "results/efficiency/vlm_testtime_cost.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(out)
