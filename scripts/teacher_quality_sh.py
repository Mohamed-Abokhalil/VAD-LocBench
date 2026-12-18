"""Diagnostic (not selection): quality of the VLM teacher on the 63 anomalous ShanghaiTech TRAINING videos of the
Zhong et al. split, whose frame masks exist in the original archive (testing/test_frame_mask). Also UCF val teacher
variants on the caption-derived val labels for comparison. Writes results/analysis/teacher_quality.json"""
import glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from vadlf.eval import Video, frame_metrics
from vadlf.eval.io import load_gt, upsample
from vadlf.utils import write_json
out = {}
mdir = ROOT / "data/raw/sh_videos/shanghaitech/testing/test_frame_mask"
for name in ("sh_W8_F4", "sh_W8_F4_dec"):
    d = ROOT / "data/vlm_cache/Qwen3-VL-4B-Instruct" / name
    vids = []
    for f in sorted(d.glob("*.npy")):
        m = mdir / f.name
        if not m.exists():
            continue
        g = np.load(m).astype(np.uint8)
        if g.any() and (g == 0).any():
            vids.append(Video(f.stem, upsample(np.load(f), g.size), g))
    r = frame_metrics(vids)
    out[name] = dict(n=len(vids), within=r["within_auroc"], macro=r["macro_auroc"])
gts, _ = load_gt(ROOT / "data/annotations/ucf/val_gt.npz")
for d in sorted(glob.glob(str(ROOT / "data/vlm_cache/*/W*"))):
    d = Path(d)
    vids = [Video(k, upsample(np.load(d / f"{k}.npy"), g.size), g) for k, g in gts.items() if (d / f"{k}.npy").exists() and g.any()]
    if len(vids) >= 90:
        r = frame_metrics(vids)
        out[f"ucf_val/{d.parent.name}/{d.name}"] = dict(n=len(vids), within=r["within_auroc"], macro=r["macro_auroc"])
for k, v in out.items():
    print(k, v["n"], round(100 * v["within"], 1), round(100 * v["macro"], 1))
write_json(ROOT / "results/analysis/teacher_quality.json", out, note="diagnostic; SH masks of training videos; UCF caption-derived val labels")
