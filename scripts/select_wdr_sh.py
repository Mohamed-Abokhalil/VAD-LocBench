"""Apply the PRE-REGISTERED ShanghaiTech selection rule (with its tie-break amendment) to the wdrsel_{clip,i3d}_sh_s* runs, using VALIDATION information only.
Step 1 (--select): writes results/wdr_selection/selection.json (no test access). Commit it.
Step 2 (--score):  scores the TEST set once for (a) the epochs/backbone chosen by the WDR rule and (b) the original rule
                   (val video-AUC only, ties -> later epoch), and writes results/wdr_selection/<rule>_<bb>_s*/metrics_sh.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
TAU = 0.10
OUT = ROOT / "results/wdr_selection"


def hist(bb, s):
    return json.loads((ROOT / f"results/wdrsel_{bb}_sh_s{s}/train_log.json").read_text())["history"]


def pick_wdr(h):
    ok = [r for r in h if r["val_wdr"] >= TAU]
    if ok:
        return max(ok, key=lambda r: (r["val_vauc_max"], r["val_wdr"], r["epoch"]))["epoch"]
    return max(h, key=lambda r: (r["val_wdr"], r["epoch"]))["epoch"]


def pick_vauc(h):
    return max(h, key=lambda r: (r["val_vauc_max"], r["epoch"]))["epoch"]


def select():
    res = {"tau": TAU, "runs": {}}
    for rule, fn in (("wdr", pick_wdr), ("vauc", pick_vauc)):
        per_bb = {}
        for bb in ("clip", "i3d"):
            sel = []
            for s in range(5):
                h = hist(bb, s); e = fn(h); r = next(x for x in h if x["epoch"] == e)
                sel.append(dict(seed=s, epoch=e, val_vauc=r["val_vauc_max"], val_wdr=r["val_wdr"]))
            per_bb[bb] = dict(selected=sel, mean_val_vauc=float(np.mean([x["val_vauc"] for x in sel])),
                              mean_val_wdr=float(np.mean([x["val_wdr"] for x in sel])))
        if rule == "wdr":
            ok = [b for b in per_bb if per_bb[b]["mean_val_wdr"] >= TAU]
            cand = ok or list(per_bb)
            key = (lambda b: (per_bb[b]["mean_val_vauc"], per_bb[b]["mean_val_wdr"])) if ok else (lambda b: per_bb[b]["mean_val_wdr"])
            chosen = max(cand, key=key)
        else:
            chosen = max(per_bb, key=lambda b: per_bb[b]["mean_val_vauc"])
        res["runs"][rule] = dict(per_backbone=per_bb, chosen_backbone=chosen)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({r: (v["chosen_backbone"], {b: (round(x["mean_val_vauc"], 3), round(x["mean_val_wdr"], 3),
                      [y["epoch"] for y in x["selected"]]) for b, x in v["per_backbone"].items()}) for r, v in res["runs"].items()}, indent=1))


def score():
    from vadlf.models.lf import LFNet
    from vadlf.train.train_lf import score_videos, DEFAULTS
    from vadlf.eval.io import save_scores
    from eval_scores import eval_file
    sel = json.loads((OUT / "selection.json").read_text())
    done = set()
    for rule, v in sel["runs"].items():
        for bb, x in v["per_backbone"].items():
            for r in x["selected"]:
                key = (bb, r["seed"], r["epoch"])
                od = OUT / f"{rule}_{bb}_s{r['seed']}"
                d = ROOT / f"results/wdrsel_{bb}_sh_s{r['seed']}"
                cfg = {**DEFAULTS, **json.loads((d / "train_log.json").read_text())["_meta"]["cfg"]}
                ind = 512 if bb == "clip" else 2048
                m = LFNet(ind, cfg["d"], cfg["layers"], cfg["heads"], cfg["window"], cfg["drop"], cfg["mode"], cfg["norm"]).cuda()
                m.load_state_dict(torch.load(d / "epochs" / f"ep{r['epoch']}.pt")); m.eval()
                sc, _ = score_videos(m, "sh", bb, "test", 0, "cuda", cfg["tta_crops"], cfg["smooth_out"])
                p = od / "scores_sh.npz"
                save_scores(p, {k: s["s"] for k, s in sc.items()}, rule=rule, backbone=bb, seed=r["seed"], epoch=r["epoch"],
                            chosen_by_rule=(bb == v["chosen_backbone"]))
                res = eval_file(p, "sh", n_boot=1000)
                print(rule, bb, r["seed"], r["epoch"], {k: round(res[k], 4) for k in ("micro_auroc", "within_auroc", "macro_auroc")})
                done.add(key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--select", action="store_true"); ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.select:
        select()
    if a.score:
        score()
