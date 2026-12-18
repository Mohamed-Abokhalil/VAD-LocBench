"""Audio shortcut checks for LF-MIL+audio on XD-Violence (reviewer request), test-time only, all 5 seeds:
  cross : each video receives the VGGish stream of another (random) test video, time-aligned by truncation/edge padding
  shift : the video's own VGGish stream circularly shifted by half its length (breaks temporal alignment, keeps content)
If audio acted only as a video-level cue, 'shift' would keep Within/Macro; if it carries event timing, 'shift' hurts.
Writes results/robustness/audio_shuffle_xd.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from vadlf.models.lf import LFNet  # noqa: E402
from vadlf.train.train_lf import DEFAULTS, load_feat  # noqa: E402
from vadlf.utils import read_split, write_json  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402
from eval_scores import eval_file  # noqa: E402

dev = "cuda" if torch.cuda.is_available() and "--cpu" not in sys.argv else "cpu"
rows = read_split("xd", "test")
feats = {r["video"]: load_feat("xd", "clip+vggish", "test", r["video"]).astype(np.float32) for r in rows}
rng = np.random.default_rng(0)
names = [r["video"] for r in rows]
donor = dict(zip(names, rng.permutation(names)))
res = {"cross": [], "shift": [], "orig": []}
for d in sorted(ROOT.glob("results/lf_m2_xd_s*")):
    cfg = {**DEFAULTS, **json.loads((d / "train_log.json").read_text())["_meta"]["cfg"]}
    m = LFNet(640, cfg["d"], cfg["layers"], cfg["heads"], cfg["window"], cfg["drop"], cfg["mode"], cfg["norm"]).to(dev)
    m.load_state_dict(torch.load(d / "model.pt", map_location=dev)); m.eval()
    for mode in ("cross", "shift"):
        scores = {}
        with torch.no_grad():
            for v in names:
                f = feats[v].copy()
                T = f.shape[0]
                if mode == "cross":
                    a = feats[donor[v]][:, :, 512:]
                    a = a[:T] if a.shape[0] >= T else np.concatenate([a, np.repeat(a[-1:], T - a.shape[0], 0)])
                    f[:, :, 512:] = a
                else:
                    f[:, :, 512:] = np.roll(f[:, :, 512:], T // 2, axis=0)
                acc = None
                for c in range(f.shape[1]):
                    s = torch.sigmoid(m.infer_video(torch.from_numpy(f[:, c]).to(dev))["s_logit"]).cpu().numpy()
                    acc = s if acc is None else acc + s
                scores[v] = acc / f.shape[1]
        p = ROOT / f"results/robustness/audio_{mode}_{d.name}/scores_xd.npz"
        save_scores(p, scores, note=f"LF-MIL+audio, test-time audio {mode}", model=d.name)
        r = eval_file(p, "xd", n_boot=0)
        res[mode].append({k: r[k] for k in ("micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})
        print(d.name, mode, {k: round(v, 4) for k, v in res[mode][-1].items()}, flush=True)
    o = json.loads((d / "metrics_xd.json").read_text())
    res["orig"].append({k: o[k] for k in ("micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})
out = {k: {m: float(np.mean([x[m] for x in v])) for m in v[0]} for k, v in res.items() if v}
write_json(ROOT / "results/robustness/audio_shuffle_xd.json", dict(mean=out, per_seed=res))
print(out)
