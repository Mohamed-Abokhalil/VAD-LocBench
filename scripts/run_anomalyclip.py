"""Score test videos with the RELEASED AnomalyCLIP checkpoints (Zanella et al., CVPR'24) on UCF / XD / SH.
Code copied (read-only) from external/AnomalyCLIP into third_party/AnomalyCLIP; features and checkpoints are read
from the parent folder. Replicates the official test path without the Lightning trainer:
  ncentroid = mean CLIP feature of all frames of the NORMAL training videos (as in on_test_start),
  test_step -> per-frame abnormal_scores (official anomaly score).
Per-frame scores are mapped to the project's common GT axis (frame t of the original video; truncated / edge-padded to
the protocol length n_snip*16).
python scripts/run_anomalyclip.py --ds ucf
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True
from vadlf.eval.io import save_scores, load_gt  # noqa: E402
from eval_scores import eval_file  # noqa: E402

PAR = Path(os.path.join(os.environ.get("VAD_DATA_ROOT", str(Path(__file__).resolve().parents[1] / "external")), r"AnomalyCLIP"))
NAMES = {"ucf": ("ucfcrime", "UCFCrime"), "xd": ("xdviolence", "XD-Violence"), "sh": ("shanghaitech", "shanghaitech")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True, choices=list(NAMES)); a = ap.parse_args()
    src = ROOT / "third_party/AnomalyCLIP"
    sys.path.insert(0, str(src)); sys.path.insert(0, str(src / "src")); os.chdir(src)
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    cname, dname = NAMES[a.ds]
    data = OmegaConf.load(src / f"configs/data/{cname}.yaml")
    model = OmegaConf.load(src / f"configs/model/anomaly_clip_{cname}.yaml")
    cfg = OmegaConf.create({"data": data, "model": model})
    txt = OmegaConf.to_yaml(cfg, resolve=True)
    txt = txt.replace("/usr/src/datasets/", str(PAR / "datasets").replace("\\", "/") + "/").replace("/usr/src/app/", str(src).replace("\\", "/") + "/")
    cfg = OmegaConf.create(txt)
    cfg.data.num_workers = 0
    work = ROOT / "work_tmp/anomalyclip" / a.ds
    work.mkdir(parents=True, exist_ok=True)
    cfg.model.save_dir = str(work)
    dm = instantiate(cfg.data)
    dm.setup("test")
    module = instantiate(cfg.model)
    ck = torch.load(PAR / f"checkpoints/{cname}/last.ckpt", map_location="cpu", weights_only=False)
    missing, unexpected = module.load_state_dict(ck["state_dict"], strict=False)
    print("missing", len(missing), missing[:4], "unexpected", len(unexpected))
    dev = "cuda"
    module.to(dev).eval()
    with torch.no_grad():
        s, n = None, 0
        for f, labels, _, _, _ in dm.train_dataloader_test_mode():
            f = f.view(-1, f.shape[-1])[: len(labels.squeeze())].to(dev)
            s = f.sum(0) if s is None else s + f.sum(0); n += f.shape[0]
        module.ncentroid = s / n
        module.visualizer = None
        out = {}
        for batch in dm.test_dataloader():
            r = module.test_step(batch, 0)
            name = Path(batch[4][0]).stem.replace(".mp4", "")
            out[name] = r["abnormal_scores"].float().cpu().numpy().ravel()
    gts, gm = load_gt(ROOT / f"data/annotations/{a.ds}/test_gt.npz")
    import re
    parts = {}
    for k, v in out.items():   # multi-event SH videos are split into parts <video>_<i> covering consecutive frame ranges
        m = re.match(r"^(.*)_(\d+)$", k)
        if m and k not in gts and m.group(1) in gts:
            parts.setdefault(m.group(1), []).append((int(m.group(2)), v))
    for b, lst in parts.items():
        out[b] = np.concatenate([v for _, v in sorted(lst)])
    sc, miss = {}, []
    for k, g in gts.items():
        cand = out.get(k)
        if cand is None:
            miss.append(k); continue
        L = g.size
        sc[k] = cand[:L] if cand.size >= L else np.concatenate([cand, np.repeat(cand[-1:], L - cand.size)])
    print("videos scored", len(sc), "missing", len(miss), miss[:5])
    p = ROOT / f"results/ckpt_anomalyclip/scores_{a.ds}.npz"
    save_scores(p, sc, resolution="frame", method="AnomalyCLIP released last.ckpt", ds=a.ds,
                note="per-frame scores mapped to common GT axis")
    res = eval_file(p, a.ds, n_boot=1000)
    print("anomalyclip", a.ds, {k: round(res[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})


if __name__ == "__main__":
    main()
