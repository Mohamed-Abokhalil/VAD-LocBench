"""Score UCF-Crime / XD-Violence test videos with the RELEASED SETAS-VAD checkpoints (Mahmoud et al., Mathematics
14(15):2821, 2026), replicating the official test logic of SETAS-VAD/src/ucf_test_setasvad.py (code copied read-only from
external/SETAS-VAD into third_party/SETAS_VAD): process_split into 256-snippet chunks WITHOUT a padding mask,
model(visual, None, prompt, lens, category_indices=None, use_refiner=False), prob1 = sigmoid(l1) (AUC head),
prob2 = 1 - refined P(normal) (AP head; monotone in l1 for SETAS). Protocol crop from the official lists (UCF 5, XD 0).
python scripts/run_setas.py --ds ucf
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True
from vadlf.utils import read_split, feat_path  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402
from eval_scores import eval_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True, choices=["ucf", "xd"])
    ap.add_argument("--tgt", default=None, help="cross-dataset transfer target")
    a = ap.parse_args()
    src = ROOT / "third_party/SETAS_VAD/src"
    sys.path.insert(0, str(src)); os.chdir(src.parent)   # official scripts run from the repo root (model/..., list/...)
    opt = importlib.import_module(f"{a.ds}_option_setasvad")
    args = opt.parser.parse_args([])
    tst = importlib.import_module("ucf_test_setasvad")
    tools = importlib.import_module("utils.tools")
    from model_setasvad import SETASVAD
    dev = "cuda"
    lm = tst.UCF_LABEL_MAP if a.ds == "ucf" else tst.XD_LABEL_MAP
    model = SETASVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                     args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, args, dev)
    model.to(dev)
    model.build_rich_prototypes(lm)
    st = torch.load(src.parent / f"model/setasvad_{a.ds}.pth", map_location=dev)
    if isinstance(st, dict) and "model_state_dict" in st:
        st = st["model_state_dict"]
    model.load_state_dict(st)
    model.eval()
    prompt = tools.get_prompt_text(lm)
    maxlen = args.visual_length
    tgt = a.tgt or a.ds
    p1, p2 = {}, {}
    with torch.no_grad():
        for r in read_split(tgt, "test"):
            f = np.asarray(np.load(feat_path(tgt, "clip", "test", r["video"]))[:, int(r["crop_test"])], np.float32)
            x, length = tools.process_split(f, maxlen)
            x = torch.from_numpy(np.asarray(x, np.float32))
            if length < maxlen:
                x = x.unsqueeze(0)
            x = x.to(dev)
            rem = length
            lens = torch.zeros(length // maxlen + 1)
            for j in range(len(lens)):
                if j == 0 and rem < maxlen:
                    lens[j] = rem
                elif rem > maxlen:
                    lens[j] = maxlen; rem -= maxlen
                else:
                    lens[j] = rem
            lens = lens.int()
            _, l1, l2, _, _, _ = model(x, None, prompt, lens, category_indices=None, use_refiner=False)
            l1 = l1.reshape(-1, l1.shape[-1])[:length]; l2 = l2.reshape(-1, l2.shape[-1])[:length]
            refine = tst.refine_scores_ucf if a.ds == "ucf" else tst.refine_scores_xd
            p1[r["video"]] = torch.sigmoid(l1.squeeze(-1)).cpu().numpy()
            p2[r["video"]] = (1 - refine(l1, l2, args.temp)[:, 0]).cpu().numpy()
    exp = "ckpt_setas" if tgt == a.ds else f"transfer_ckpt_setas_{a.ds}2{tgt}"
    out = ROOT / "results" / exp
    meta = dict(method="SETAS-VAD released", ckpt=f"setasvad_{a.ds}.pth", ds=a.ds, source=os.path.join(os.environ.get("VAD_DATA_ROOT", str(Path(__file__).resolve().parents[1] / "external")), "SETAS-VAD"))
    save_scores(out / f"scores_{tgt}.npz", p1, head="prob1(binary)", **meta)
    save_scores(out / f"scores_{tgt}_head2.npz", p2, head="prob2(refined)", **meta)
    for h in ("", "_head2"):
        r = eval_file(out / f"scores_{tgt}{h}.npz", tgt, n_boot=1000)
        print(exp, h or "head1", {k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})


if __name__ == "__main__":
    main()
