"""Train the localization-faithful model (and its plain-MIL ablation) on cached CLIP/I3D features.

Model selection uses ONLY the validation split (held-out training videos):
  UCF: val Within-AUROC on UCA-derived GT + val video-AUC  (criterion 'within+vauc')
  XD/SH: val video-AUC (video labels only)                  (criterion 'vauc')
Test scores are produced for the selected epoch only.

python -m vadlf.train.train_lf --config configs/lf_ucf.yaml --seed 0 --exp lf_ucf_s0
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from vadlf.utils import ROOT, read_split, write_json, feat_path
from vadlf.models.lf import LFNet
from vadlf.losses.lf_losses import mil_bce, intra_rank, normal_flat, tv, centered_mil, bottom_neg, pseudo_bce
from vadlf.eval import Video, frame_metrics, weighted_auroc, event_map, operating_points
from vadlf.eval.io import save_scores, load_gt, upsample

DEFAULTS = dict(
    ds="ucf", bb="clip", d=256, layers=2, heads=4, window=8, drop=0.1, mode="add", norm="center",
    epochs=10, batch=64, lr=2e-4, wd=1e-3, warmup_epochs=1,
    w_mil=1.0, w_vid=1.0, w_final=1.0, w_rank=1.0, w_flat=0.1, w_tv=0.0,
    rank_pos=0.1, rank_neg=0.5, rank_tau=1.0, rank_gap=0, rank_pairs=64,
    teacher="ema", ema=0.99, teacher_src="a+l",
    feat_noise=0.0, criterion="auto", test_crop=None, train_split="train_sub", val_split="val",
    final_train=False, skip_test=False, w_cmil=0.0, cmil_bottom=False, l_input="shared", res_win=16, w_lmil=0.0,
    k_div=16, w_bneg=0.0, bneg_frac=0.3, w_pl=0.0, pl_hi=0.7, pl_lo=0.2, pl_start=2, tta_crops=False, smooth_out=0, delta_in=False, train_view="pool", crop_prob=0.5,
    vlm_teacher="", w_vrank=0.0, vrank_on="l", vrank_pos=0.2, vrank_neg=0.4,
)


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class MultiMM:
    """Concatenate several per-backbone memmaps [N,C,T,D_b] along D; backbones with 1 crop are broadcast."""
    def __init__(self, mms):
        self.mms = mms
        C = max(m.shape[1] for m in mms)
        self.shape = (mms[0].shape[0], C, mms[0].shape[2], sum(m.shape[3] for m in mms))

    def __getitem__(self, key):
        i, c = key
        return np.concatenate([np.asarray(m[i, min(c, m.shape[1] - 1)]) for m in self.mms], -1)


def load_feat(ds, bbs, split, video):
    """Full-length features [T, C, D] for (possibly '+'-joined) backbones, aligned to the first backbone length."""
    arrs = [np.load(feat_path(ds, b, split, video), mmap_mode="r") for b in bbs.split("+")]
    if len(arrs) == 1:
        return arrs[0]
    T = arrs[0].shape[0]; C = max(a.shape[1] for a in arrs)
    out = []
    for a in arrs:
        a = np.asarray(a[:T], np.float32)
        if a.shape[0] < T:
            a = np.concatenate([a, np.repeat(a[-1:], T - a.shape[0], 0)])
        if a.shape[1] < C:
            a = np.repeat(a, C, 1) if a.shape[1] == 1 else a
        out.append(a)
    return np.concatenate(out, -1)


class TrainData:
    def __init__(self, ds, bb, split):
        bbs = bb.split("+")
        d = ROOT / f"data/features/{ds}/{bbs[0]}"
        self.meta = json.loads((d / "train_T256_meta.json").read_text())
        mms = [np.load(ROOT / f"data/features/{ds}/{b}/train_T256.f16.npy", mmap_mode="r") for b in bbs]
        self.mm = mms[0] if len(mms) == 1 else MultiMM(mms)
        self.bb = bb; self.ds = ds
        self.vt = None
        names = {r["video"] for r in read_split(ds, split)}
        idx = [i for i, v in enumerate(self.meta["videos"]) if v in names]
        lab = np.array(self.meta["labels"])
        self.ab = np.array([i for i in idx if lab[i] == 1])
        self.no = np.array([i for i in idx if lab[i] == 0])
        self.len = np.array(self.meta["lengths"])
        self.nsnip = np.array(self.meta["n_snip"])
        self.dir = d / "train"
        self.C = self.mm.shape[1]

    def batch(self, rng, B, view="pool", crop_prob=0.5):
        h = B // 2
        ia = rng.choice(self.ab, h, replace=len(self.ab) < h)
        ino = rng.choice(self.no, h, replace=len(self.no) < h)
        ids = np.concatenate([ino, ia])
        crops = rng.integers(0, self.C, len(ids))
        x = np.stack([self.mm[i, c] for i, c in zip(ids, crops)]).astype(np.float32)
        y = np.concatenate([np.zeros(h), np.ones(h)])
        L = self.len[ids].copy()
        if view != "pool":   # full-resolution random 256-snippet window for long videos
            T = x.shape[1]
            for j, (i, c) in enumerate(zip(ids, crops)):
                full = self.nsnip[i]
                if full <= T or (view == "crop_normal" and y[j] == 1) or rng.random() > crop_prob:
                    continue
                f = load_feat(self.ds, self.bb, "train", self.meta["videos"][i])
                s0 = int(rng.integers(0, full - T + 1))
                x[j] = np.asarray(f[s0:s0 + T, c], np.float32)
                L[j] = T
        mask = np.arange(x.shape[1])[None] < L[:, None]
        return torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(y), ids, crops

    def load_teacher(self, cache_dir, tmax=256):
        """Per-video teacher snippet scores pooled exactly like the features (uniform average to tmax)."""
        from vadlf.data.cache import uniform_extract
        d = ROOT / cache_dir
        vt = np.full((len(self.meta["videos"]), tmax), np.nan, np.float32)
        for i, v in enumerate(self.meta["videos"]):
            f = d / f"{v}.npy"
            if f.exists():
                q = np.load(f).astype(np.float32)
                q = uniform_extract(q[:, None], tmax)[:, 0] if q.size > tmax else q
                vt[i, :q.size] = q
        self.vt = vt
        return int(np.isfinite(vt[:, 0]).sum())

    def steps_per_epoch(self, B):
        return max(20, len(self.ab) // (B // 2))   # floor only affects tiny datasets (SH: 57 anomalous videos)


def _smooth(x, k):
    if k <= 1:
        return x
    kern = np.ones(k) / k
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, kern, mode="valid")


def score_videos(model, ds, bb, split, crop_default, device, tta=False, smooth_out=0):
    rows = read_split(ds, split)
    out = {}
    model.eval()
    for r in rows:
        f = load_feat(ds, bb, split, r["video"])
        crop = int(r.get("crop_test") or crop_default) if f.shape[1] > 1 else 0
        crops = range(f.shape[1]) if (tta and f.shape[1] > 1) else [min(crop, f.shape[1] - 1)]
        acc = None
        for c in crops:
            x = torch.from_numpy(np.asarray(f[:, c], np.float32)).to(device)
            o = model.infer_video(x)
            cur = dict(s=torch.sigmoid(o["s_logit"]).cpu().numpy(), z=float(o["z"]),
                       a=torch.sigmoid(o["a"]).cpu().numpy(), lt=o["lt"].cpu().numpy())
            acc = cur if acc is None else {k: acc[k] + cur[k] for k in acc}
        acc = {k: v / len(crops) for k, v in acc.items()}
        for k in ("s", "a", "lt"):
            acc[k] = _smooth(acc[k], smooth_out)
        out[r["video"]] = acc
    model.train()
    return out, rows


def val_metrics(sc, rows, ds):
    """Video-level AUC (max of s) + (UCF) frame Within/Macro-AUROC on UCA val GT."""
    y = np.array([int(r["label"]) for r in rows])
    vmax = np.array([sc[r["video"]]["s"].max() for r in rows])
    vz = np.array([sc[r["video"]]["z"] for r in rows])
    res = dict(val_vauc_max=weighted_auroc(vmax, y), val_vauc_z=weighted_auroc(vz, y))
    from vadlf.eval.metrics import wdr   # label-free Within-video Dispersion Ratio (video labels only)
    res["val_wdr"] = wdr({r["video"]: sc[r["video"]]["s"] for r in rows}, {r["video"]: int(r["label"]) for r in rows})["wdr"]
    gp = ROOT / f"data/annotations/{ds}/val_gt.npz"
    if gp.exists():
        gts, gm = load_gt(gp)
        vids = [Video(k, upsample(sc[k]["s"], g.size), g) for k, g in gts.items() if k in sc]
        m = frame_metrics(vids)
        res.update(val_within=m["within_auroc"], val_macro=m["macro_auroc"], val_micro=m["micro_auroc"],
                   val_ap=m["micro_ap"], val_evmap=event_map(vids)["event_map_avg"],
                   val_rec1=operating_points(vids, fprs=(0.01,))["frame_recall@fpr0.01"])
    return res


def criterion_value(vm, crit):
    if crit == "within+vauc":
        return vm.get("val_within", 0.5) + vm["val_vauc_max"]
    return vm["val_vauc_max"]


def train(cfg: dict, seed: int, exp: str):
    cfg = {**DEFAULTS, **cfg}
    if cfg["criterion"] == "auto":
        cfg["criterion"] = "within+vauc" if cfg["ds"] == "ucf" else "vauc"
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda"
    out_dir = ROOT / "results" / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    data = TrainData(cfg["ds"], cfg["bb"], "train" if cfg["final_train"] else cfg["train_split"])
    in_dim = data.mm.shape[-1]
    if cfg["vlm_teacher"]:
        print("teacher videos:", data.load_teacher(cfg["vlm_teacher"]), flush=True)
    model = LFNet(in_dim, cfg["d"], cfg["layers"], cfg["heads"], cfg["window"], cfg["drop"], cfg["mode"], cfg["norm"],
                  l_input=cfg["l_input"], res_win=cfg["res_win"], delta_in=cfg["delta_in"]).to(device)
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    spe = data.steps_per_epoch(cfg["batch"])
    total = spe * cfg["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total, pct_start=0.1)
    crop_default = 0
    hist, best, best_state = [], -1e9, None
    step = 0
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        logs = []
        for _ in range(spe):
            x, m, y, ids, _c = data.batch(rng, cfg["batch"], cfg["train_view"], cfg["crop_prob"])
            x, m, y = x.to(device), m.to(device), y.to(device)
            if cfg["feat_noise"] > 0:
                x = x + cfg["feat_noise"] * torch.randn_like(x)
            o = model(x, m)
            loss = cfg["w_mil"] * mil_bce(o["a"], m, y, cfg["k_div"])
            lv = {}
            if cfg["w_vrank"] > 0 and data.vt is not None:
                q = torch.from_numpy(data.vt[ids]).to(device)
                has = torch.isfinite(q[:, 0]) & (y == 1)
                if cfg["train_view"] != "pool":
                    has = has & torch.from_numpy(data.nsnip[ids] <= 256).to(device)   # windows break alignment
                if has.any():
                    tgt = o["lt"] if (cfg["vrank_on"] == "l" and cfg["mode"] != "mil") else o["a"]
                    yy = has.float()
                    qq = torch.nan_to_num(q, nan=0.0)
                    lv["vrank"] = intra_rank(tgt, m, qq, yy, cfg["vrank_pos"], cfg["vrank_neg"], cfg["rank_tau"], cfg["rank_pairs"])
                    loss = loss + cfg["w_vrank"] * lv["vrank"]
            if cfg["w_bneg"] > 0:
                lv["bneg"] = bottom_neg(o["a"], m, y, cfg["bneg_frac"])
                loss = loss + cfg["w_bneg"] * lv["bneg"]
            if cfg["w_pl"] > 0 and ep >= cfg["pl_start"]:
                with torch.no_grad():
                    qa = torch.sigmoid(teacher(x, m)["a"])
                lv["pl"] = pseudo_bce(o["a"], m, y, qa, cfg["pl_hi"], cfg["pl_lo"])
                loss = loss + cfg["w_pl"] * lv["pl"]
            if cfg["mode"] != "mil":
                lv["vid"] = F.binary_cross_entropy_with_logits(o["z"], y)
                lv["final"] = mil_bce(o["s_logit"], m, y, cfg["k_div"])
                loss = loss + cfg["w_vid"] * lv["vid"] + cfg["w_final"] * lv["final"]
                if ep >= cfg["warmup_epochs"] and cfg["w_rank"] > 0:
                    with torch.no_grad():
                        to = teacher(x, m) if cfg["teacher"] == "ema" else o
                        q = {"a": to["a"], "l": to["lt"], "a+l": torch.sigmoid(to["a"]) + torch.sigmoid(to["lt"])}[cfg["teacher_src"]]
                    lv["rank"] = intra_rank(o["lt"], m, q.detach(), y, cfg["rank_pos"], cfg["rank_neg"],
                                            cfg["rank_tau"], cfg["rank_pairs"], cfg["rank_gap"])
                    loss = loss + cfg["w_rank"] * lv["rank"]
                elif cfg["w_rank"] > 0:
                    # warm-up: align localisation with MIL evidence ordering (within-video only)
                    lv["rank"] = intra_rank(o["lt"], m, o["a"].detach(), y, cfg["rank_pos"], cfg["rank_neg"],
                                            cfg["rank_tau"], cfg["rank_pairs"], cfg["rank_gap"])
                    loss = loss + cfg["w_rank"] * lv["rank"]
                if cfg["w_lmil"] > 0:   # plain MIL on the (residual-feature) localisation logits
                    lv["lmil"] = mil_bce(o["l"], m, y)
                    loss = loss + cfg["w_lmil"] * lv["lmil"]
                if cfg["w_cmil"] > 0:
                    lv["cmil"] = centered_mil(o["lt"], m, y, F.softplus(model.cm_scale), model.cm_bias, bottom=cfg["cmil_bottom"])
                    loss = loss + cfg["w_cmil"] * lv["cmil"]
                if cfg["w_flat"] > 0:
                    lv["flat"] = normal_flat(o["lt"], m, y)
                    loss = loss + cfg["w_flat"] * lv["flat"]
                if cfg["w_tv"] > 0:
                    lv["tv"] = tv(o["lt"], m)
                    loss = loss + cfg["w_tv"] * lv["tv"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); step += 1
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(cfg["ema"]).add_(ps.detach(), alpha=1 - cfg["ema"])
            logs.append(dict(loss=float(loss.detach()), **{k: float(v.detach()) for k, v in lv.items()}))
        # validation (held-out TRAIN videos only)
        if cfg["final_train"]:
            vm = {}
            crit = ep  # last epoch
        else:
            sc, rows = score_videos(model, cfg["ds"], cfg["bb"], cfg["val_split"], crop_default, device, cfg["tta_crops"], cfg["smooth_out"])
            vm = val_metrics(sc, rows, cfg["ds"])
            crit = criterion_value(vm, cfg["criterion"])
            if cfg.get("select") == "last":   # final iterate, like the retrained baselines
                crit = ep
        rec = dict(epoch=ep, **{k: float(np.mean([l[k] for l in logs if k in l])) for k in logs[0]}, **vm,
                   crit=float(crit), sec=time.time() - t0)
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if cfg.get("save_epochs"):   # keep every epoch for post-hoc pre-registered selection
            (out_dir / "epochs").mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out_dir / "epochs" / f"ep{ep}.pt")
        if crit > best:
            best, best_state = crit, copy.deepcopy(model.state_dict())
            best_ep = ep
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "model.pt")
    summ = dict(history=hist, selected_epoch=best_ep, best_crit=best, best_val=hist[best_ep],
                n_params=sum(p.numel() for p in model.parameters()))
    if cfg["skip_test"]:   # development runs: validation only, test never scored
        write_json(out_dir / "train_log.json", summ, cfg=cfg, seed=seed)
        return out_dir
    sc, rows = score_videos(model, cfg["ds"], cfg["bb"], "test", crop_default, device, cfg["tta_crops"], cfg["smooth_out"])
    meta = dict(exp=exp, seed=seed, cfg=cfg, selected_epoch=best_ep)
    save_scores(out_dir / f"scores_{cfg['ds']}.npz", {k: v["s"] for k, v in sc.items()}, **meta)
    save_scores(out_dir / f"scores_{cfg['ds']}_mil.npz", {k: v["a"] for k, v in sc.items()}, head="a", **meta)
    save_scores(out_dir / f"scores_{cfg['ds']}_loc.npz", {k: v["lt"] for k, v in sc.items()}, head="lt", **meta)
    write_json(out_dir / "train_log.json", summ, cfg=cfg, seed=seed)
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides key=value (yaml-parsed)")
    ap.add_argument("--n-boot", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / a.config)) if a.config != "none" else {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    od = train(cfg, a.seed, a.exp)
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_scores import eval_file
    ds = {**DEFAULTS, **cfg}["ds"]
    if {**DEFAULTS, **cfg}["skip_test"]:
        print("VAL", json.dumps(json.loads((od / "train_log.json").read_text())["best_val"]))
        raise SystemExit
    for tag in ("", "_mil"):
        r = eval_file(od / f"scores_{ds}{tag}.npz", ds, n_boot=a.n_boot)
        print(tag or "final", {k: round(r[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc",
                                                         "event_map_avg", "frame_recall@fpr0.01", "r_mean_auroc")})
