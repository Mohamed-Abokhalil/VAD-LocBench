"""Runtime: inference time per video-minute on precomputed features (UCF test, RTX 4090), CLIP ViT-B/16 image
throughput for an end-to-end estimate, VLM-teacher cost from its logs. Also A4: LF-MIL+audio with audio zeroed at test.
Writes results/efficiency/timing.json and results/robustness/missing_audio_xd.json"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from vadlf.models.lf import LFNet  # noqa: E402
from vadlf.train.train_lf import score_videos, DEFAULTS, load_feat  # noqa: E402
from vadlf.utils import read_split, write_json  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402

FPS = 30.0


def load_model(d, in_dim=512):
    cfg = {**DEFAULTS, **json.loads((d / "train_log.json").read_text())["_meta"]["cfg"]}
    m = LFNet(in_dim, cfg["d"], cfg["layers"], cfg["heads"], cfg["window"], cfg["drop"], cfg["mode"], cfg["norm"]).cuda()
    m.load_state_dict(torch.load(d / "model.pt")); m.eval()
    return m, cfg


def time_ours():
    m, cfg = load_model(ROOT / "results/lf_m1_ucf_s0")
    rows = read_split("ucf", "test")
    feats = [torch.from_numpy(np.asarray(np.load(ROOT / f"data/features/ucf/clip/test/{r['video']}.npy"), np.float32)).cuda() for r in rows]
    minutes = sum(f.shape[0] * 16 / FPS / 60 for f in feats)
    for tta in (False, True):
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            for f in feats:
                for c in (range(f.shape[1]) if tta else [5]):
                    m.infer_video(f[:, c])
        torch.cuda.synchronize()
        yield ("ours_tta10" if tta else "ours_1crop"), (time.time() - t0) / minutes * 1000


def clip_throughput():
    sys.path.insert(0, str(ROOT / "third_party/VadCLIP/src")); sys.dont_write_bytecode = True
    import clip
    model, _ = clip.load("ViT-B/16", "cuda")
    x = torch.randn(256, 3, 224, 224, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        for _ in range(3):
            model.encode_image(x)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10):
            model.encode_image(x)
        torch.cuda.synchronize()
    return 2560 / (time.time() - t0)


def vlm_cost():
    secs = 0.0; n = 0
    for f in ("logs/vlm_train_cls.out", "logs/vlm_val_cls.out"):
        last = 0.0
        for line in open(ROOT / f, encoding="utf-8", errors="ignore"):
            mm = re.search(r'"sec": ([0-9.]+), "done": ([0-9]+)', line)
            if mm:
                s = float(mm.group(1))
                if s < last:          # restarted run segment
                    secs += last
                last = s; n += 1
        secs += last
    return secs / 3600.0, n


def missing_audio():
    res = []
    for d in sorted(ROOT.glob("results/lf_m2_xd_s*")):
        m, cfg = load_model(d, in_dim=512 + 128)
        rows = read_split("xd", "test")
        scores = {}
        with torch.no_grad():
            for r in rows:
                f = load_feat("xd", "clip+vggish", "test", r["video"]).astype(np.float32)
                f[..., 512:] = 0.0                      # audio missing at test time
                acc = None
                for c in range(f.shape[1]):
                    o = m.infer_video(torch.from_numpy(f[:, c]).cuda())
                    s = torch.sigmoid(o["s_logit"]).cpu().numpy()
                    acc = s if acc is None else acc + s
                scores[r["video"]] = acc / f.shape[1]
        out = ROOT / f"results/robust_noaudio_{d.name}/scores_xd.npz"
        save_scores(out, scores, note="LF-MIL+audio with VGGish zeroed at test", model=d.name)
        from eval_scores import eval_file
        r = eval_file(out, "xd", n_boot=200)
        res.append({k: r[k] for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})
    agg = {k: float(np.mean([x[k] for x in res])) for k in res[0]}
    write_json(ROOT / "results/robustness/missing_audio_xd.json", dict(per_seed=res, mean=agg))
    return agg


if __name__ == "__main__":
    t = dict(time_ours())
    thr = clip_throughput()
    imgs_per_min = 60 * FPS / 16 * 10      # one frame per 16-frame snippet, 10 crops
    t["clip_vitb16_imgs_per_s"] = thr
    t["clip_feature_ms_per_video_minute_10crop"] = imgs_per_min / thr * 1000
    t["end_to_end_ms_per_video_minute_ours_tta10_excl_decoding"] = t["clip_feature_ms_per_video_minute_10crop"] + t["ours_tta10"]
    h, n = vlm_cost()
    t["vlm_teacher_gpu_hours_logged"] = h; t["vlm_teacher_videos_logged"] = n
    write_json(ROOT / "results/efficiency/timing.json", t)
    print(t)
    print("missing audio", missing_audio())
