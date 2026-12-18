"""Training-free test-time VLM baseline (reviewer request): Qwen3-VL-4B, GENERIC prompt (no class label at test time),
probability-weighted yes/no readout per 8-snippet window, averaged per snippet; scored on all UCF-Crime test videos.
Converts data/vlm_cache/Qwen3-VL-4B-Instruct/test_W8_F4[_dec] into results/vlm_testtime_ucf/scores_ucf[_dec].npz."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from vadlf.utils import read_split  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402
from eval_scores import eval_file  # noqa: E402

for tag, d in (("", "test_W8_F4"), ("_dec", "test_W8_F4_dec")):
    cache = ROOT / "data/vlm_cache/Qwen3-VL-4B-Instruct" / d
    sc = {r["video"]: np.load(cache / f"{r['video']}.npy") for r in read_split("ucf", "test")}
    p = ROOT / f"results/vlm_testtime_ucf/scores_ucf{tag}.npz"
    save_scores(p, sc, method="Qwen3-VL-4B zero-shot (generic prompt)", readout="decoded" if tag else "probability-weighted")
    r = eval_file(p, "ucf", n_boot=1000)
    print(tag or "prob", {k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})
