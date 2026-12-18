"""Gate: val Within/Macro of the training-free VLM teacher scores (anomalous val videos only; Within needs mixed videos)."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from vadlf.eval import Video, frame_metrics
from vadlf.eval.io import load_gt, upsample
cache = ROOT / "data/vlm_cache" / (sys.argv[1] if len(sys.argv) > 1 else "Qwen3-VL-4B-Instruct/W8_F4")
gts, _ = load_gt(ROOT / "data/annotations/ucf/val_gt.npz")
vids = [Video(k, upsample(np.load(cache / f"{k}.npy"), g.size), g) for k, g in gts.items() if (cache / f"{k}.npy").exists() and g.any()]
m = frame_metrics(vids)
r = dict(n=len(vids), within=m["within_auroc"], macro=m["macro_auroc"])
print(r); (ROOT / "results/dev_probe").mkdir(parents=True, exist_ok=True)
(ROOT / f"results/dev_probe/vlm_val_{cache.parent.name}_{cache.name}.json").write_text(json.dumps(r, indent=1))
