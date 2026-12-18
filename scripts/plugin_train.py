"""Plug-in harness: retrain a CLIP-based WS-VAD baseline with its OFFICIAL loss/optimizer/schedule (re-implemented
loop, final iterate, no test-based selection) and optionally add *external within-video evidence*:

  --audio           (audio control) VGGish stream fused at the input exactly like LF-MIL's early fusion, as a
                    residual projection  v <- v + Linear(LayerNorm(a)),  Linear zero-initialised (starts = baseline).
  --teacher DIR     (VLM-teacher plug-in) within-video pairwise ranking loss on anomalous training videos,
                    pseudo-positives = top 20% / pseudo-negatives = bottom 40% of the frozen teacher's snippet scores,
                    applied to the method's binary-head logits (same loss and constants as LF-MIL+T, w = --w-teacher).

Methods: vadclip (VadCLIP, AAAI'24), dsanet (DSANet, AAAI'26). Datasets: ucf, xd, sh (sh uses the UCF option set).
Scoring replicates scripts/infer_clipvad.py (256-snippet chunks, padding mask, protocol crop, training label map).
python scripts/plugin_train.py --method vadclip --ds xd --seed 0 --audio
"""
import argparse
import csv
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True
from vadlf.utils import read_split, feat_path, write_json  # noqa: E402
from vadlf.eval.io import save_scores  # noqa: E402
from vadlf.losses.lf_losses import intra_rank  # noqa: E402
from eval_scores import eval_file  # noqa: E402

LM = {
    "ucf": {'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault',
            'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents',
            'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing',
            'Vandalism': 'vandalism'},
    "xd": {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident',
           'G': 'explosion'},
    "sh": {'Normal': 'normal', 'Abnormal': 'abnormal'},
}
SRC = {"vadclip": ROOT / "third_party/VadCLIP/src", "dsanet": ROOT / "third_party/DSANet/src"}
A_DIM = 128


def is_normal(lab, lm):
    return lm.get(lab.split("-")[0], lab) == "normal"


def setup_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed); random.seed(seed)


def align(a, T):
    a = np.asarray(a[:T], np.float32)
    if a.shape[0] < T:
        a = np.concatenate([a, np.repeat(a[-1:], T - a.shape[0], 0)])
    return a


_CACHE = {}


def _cached(p):
    if p not in _CACHE:
        _CACHE[p] = np.load(p)
    return _CACHE[p]


class TrainSet(Dataset):
    """Rows = (video, crop, label string). Uses the project caches data/features/<ds>/<bb>/train_T256.f16.npy, which hold
    every training video pooled exactly like the official process_feat (uniform average to 256 if longer, zero-pad
    otherwise; verified identical to VadCLIP tools.uniform_extract). VGGish / teacher streams pooled identically."""

    def __init__(self, ds, rows, maxlen, tools, audio, teacher_dir):
        from vadlf.data.cache import uniform_extract
        self.ue = uniform_extract
        self.ds, self.rows, self.maxlen = ds, rows, maxlen
        d = ROOT / f"data/features/{ds}"
        self.meta = json.loads((d / "clip/train_T256_meta.json").read_text())
        self.idx = {v: i for i, v in enumerate(self.meta["videos"])}
        self.mm = _cached(d / "clip/train_T256.f16.npy")  # full load: random memmap reads on the HDD are I/O-bound
        self.am = _cached(d / "vggish/train_T256.f16.npy") if audio else None
        self.tdir = (ROOT / teacher_dir) if teacher_dir else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        v, c, lab = self.rows[i]
        j = self.idx[v]
        L = int(self.meta["lengths"][j])
        parts = [np.asarray(self.mm[j, c], np.float32)]
        if self.am is not None:
            parts.append(np.asarray(self.am[j, 0], np.float32))
        if self.tdir is not None:
            p = self.tdir / f"{v}.npy"
            q = np.full(self.maxlen, np.nan, np.float32)
            if p.exists():
                t = np.load(p).astype(np.float32)
                n = int(self.meta["n_snip"][j])
                t = align(t, n)
                t = self.ue(t[:, None], self.maxlen)[:, 0] if n > self.maxlen else t
                q[:len(t)] = t
            parts.append(q[:, None])
        return torch.from_numpy(np.concatenate(parts, -1)), lab, L


class Plug(nn.Module):
    def __init__(self, base, audio, width=512):
        super().__init__()
        self.base, self.audio, self.width = base, audio, width
        if audio:
            self.aproj = nn.Sequential(nn.LayerNorm(A_DIM), nn.Linear(A_DIM, width))
            nn.init.zeros_(self.aproj[1].weight); nn.init.zeros_(self.aproj[1].bias)

    def fuse(self, x):
        v = x[..., :self.width]
        if self.audio:
            v = v + self.aproj(x[..., self.width:self.width + A_DIM])
        return v


def build(method, ds, seed, extra):
    src = SRC[method]
    sys.path.insert(0, str(src)); os.chdir(src)
    optname = "xd_option" if ds == "xd" else "ucf_option"
    args = importlib.import_module(optname).parser.parse_args([])
    args.seed = seed
    for k, v in extra.items():
        setattr(args, k, v)
    if ds == "sh":
        args.classes_num = 2
    trn = importlib.import_module(("xd" if ds == "xd" else "ucf") + ("_train_lf" if method == "vadclip" else "_train"))
    tst = importlib.import_module(("xd" if ds == "xd" else "ucf") + "_test")
    tools = importlib.import_module("utils.tools")
    model_mod = importlib.import_module("model")
    dev = "cuda"
    if method == "vadclip":
        base = model_mod.CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                                 args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, dev)
    else:
        base = model_mod.DSANet(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head,
                                args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, args, dev)
    return args, trn, tst, tools, base


def forward(method, net, x, mask, prompt, lengths, args):
    v = net.fuse(x)
    if method == "vadclip":
        tf, l1, l2 = net.base(v, mask, prompt, lengths)
        return tf, l1, l2, None, None, None
    out = net.base(v, mask, prompt, lengths, args.DNP_use)
    if args.DNP_use:
        return out[0], out[1], out[2], out[3], out[4], out[5]
    return out[0], out[1], out[2], out[3], out[4], None


def train_rows(ds):
    rows = []
    split = read_split(ds, "train")
    C = np.load(feat_path(ds, "clip", "train", split[0]["video"]), mmap_mode="r").shape[1]
    for r in split:
        lab = r["cls"] if ds == "ucf" else (r.get("xd_label") or r["cls"])
        if ds == "sh":
            lab = "Normal" if int(r["label"]) == 0 else "Abnormal"
        for c in range(C):
            rows.append((r["video"], c, lab))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(SRC))
    ap.add_argument("--ds", required=True, choices=["ucf", "xd", "sh"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--teacher", default="")
    ap.add_argument("--w-teacher", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=0, help="override (smoke tests only)")
    a = ap.parse_args()
    var = ("av" if a.audio else "") + ("T" if a.teacher else "") or "plain"
    exp = f"plug_{a.method}_{a.ds}_{var}{a.tag}_s{a.seed}"
    od = ROOT / "results" / exp
    od.mkdir(parents=True, exist_ok=True)
    if (od / f"metrics_{a.ds}.json").exists():
        print("done", exp); return
    setup_seed(a.seed)
    args, trn, tst, tools, base = build(a.method, a.ds, a.seed, {"max_epoch": a.epochs} if a.epochs else {})
    dev = "cuda"
    net = Plug(base, a.audio).to(dev)
    lm = LM[a.ds]
    prompt = tools.get_prompt_text(lm)
    rows = train_rows(a.ds)
    maxlen = args.visual_length
    mk = lambda rr: TrainSet(a.ds, rr, maxlen, tools, a.audio, a.teacher)  # noqa: E731
    g = torch.Generator(); g.manual_seed(a.seed)
    balanced = a.ds in ("ucf", "sh")
    if balanced:
        nl = DataLoader(mk([r for r in rows if is_normal(r[2], lm)]), batch_size=args.batch_size, shuffle=True,
                        drop_last=True, generator=g, num_workers=0)
        if a.ds == "sh":   # SH: 63 anomalous training videos x 1 crop < batch 64 -> batch 16, anomalous resampled
            from torch.utils.data import RandomSampler
            args.batch_size = 16
            nl = DataLoader(mk([r for r in rows if is_normal(r[2], lm)]), batch_size=16, shuffle=True, drop_last=True,
                            generator=g, num_workers=0)
            ads = mk([r for r in rows if not is_normal(r[2], lm)])
            al = DataLoader(ads, batch_size=16, sampler=RandomSampler(ads, replacement=True, num_samples=len(nl) * 16,
                                                                     generator=g), drop_last=True, num_workers=0)
        else:
            al = DataLoader(mk([r for r in rows if not is_normal(r[2], lm)]), batch_size=args.batch_size, shuffle=True,
                            drop_last=True, generator=g, num_workers=0)
        n_batches = min(len(nl), len(al))
    else:
        tl = DataLoader(mk(rows), batch_size=args.batch_size, shuffle=True, generator=g, num_workers=0)
        n_batches = len(tl)
    if a.method == "vadclip":
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
        sch = torch.optim.lr_scheduler.MultiStepLR(opt, args.scheduler_milestones, args.scheduler_rate)
        opts = [opt]
    else:
        ref = [p for n, p in net.named_parameters() if p.requires_grad and "video_anomaly_refiner" in n]
        main_p = [p for n, p in net.named_parameters() if p.requires_grad and "video_anomaly_refiner" not in n]
        opt_r = trn.StableAdamW([{"params": ref}], lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10)
        tot = args.max_epoch * ((len(nl) + len(al)) if balanced else n_batches)
        sch_r = trn.WarmCosineScheduler(opt_r, base_value=args.lr, final_value=args.lr * 0.1, total_iters=tot, warmup_iters=100)
        opt = torch.optim.AdamW([{"params": main_p}], lr=args.lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epoch)
        opts = [opt, opt_r]
    W = net.width + (A_DIM if a.audio else 0)
    n_cls_txt = len(lm) - 1
    t0 = time.time(); hist = []; nan_skips = 0
    for e in range(args.max_epoch):
        net.train()
        it = zip(nl, al) if balanced else ((b, None) for b in tl)
        tot_l = {"l1": 0.0, "l2": 0.0, "teach": 0.0}
        for i, (b1, b2) in enumerate(it):
            if b2 is not None:
                x = torch.cat([b1[0], b2[0]]); labs = list(b1[1]) + list(b2[1]); L = torch.cat([b1[2], b2[2]])
            else:
                x, labs, L = b1
                labs = list(labs)
            x = x.to(dev); L = L.to(dev)
            q = x[..., W] if a.teacher else None
            x = x[..., :W]
            tl_enc = tools.get_batch_label(labs, prompt, lm).to(dev)
            tf, l1, l2, l3, l4, dnp = forward(a.method, net, x, None, prompt, L, args)
            if not (torch.isfinite(l1).all() and torch.isfinite(l2).all()):   # numerical guard (never fires without NaN/Inf)
                nan_skips += 1
                continue
            loss1 = trn.CLAS2(l1, tl_enc, L, dev); loss2 = trn.CLASM(l2, tl_enc, L, dev)
            loss3 = torch.zeros(1, device=dev)
            tn = tf[0] / tf[0].norm(dim=-1, keepdim=True)
            for j in range(1, tf.shape[0]):
                loss3 += torch.abs(tn @ (tf[j] / tf[j].norm(dim=-1, keepdim=True)))
            if a.method == "vadclip":
                loss = loss1 + loss2 + ((loss3 / 13 * 1e-1) if a.ds != "xd" else (loss3 / 6 * 1e-4))
            else:
                loss3 = loss3 / (6 if a.ds == "xd" else 13)
                loss4 = trn.CLASM_EVENT(l3, tl_enc, L, dev); loss5 = trn.CLASM_BKG(l4, tl_enc, L, dev)
                if args.DNP_use:
                    cons = trn.consistency_loss_fn(logits1=l1, original_features=dnp["original_features"],
                                                   reconstructed_features=dnp["reconstructed_features"], lengths=L)
                    loss = loss1 + loss2 * args.loss2_weight + loss3 + loss4 + loss5 + cons + dnp["g_loss"]
                else:
                    loss = loss1 + loss2 + loss3 + loss4 + loss5
            if a.teacher:
                y = torch.tensor([not is_normal(s, lm) for s in labs], device=dev)
                has = y & torch.isfinite(q[:, 0])
                if has.any():
                    m = torch.arange(x.shape[1], device=dev)[None] < L[:, None]
                    lt = intra_rank(l1.squeeze(-1), m, torch.nan_to_num(q, nan=0.0), has.float(), 0.2, 0.4, 1.0, 64)
                    loss = loss + a.w_teacher * lt
                    tot_l["teach"] += float(lt)
            for o in opts:
                o.zero_grad()
            loss.backward()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
                for o in opts:   # numerical guard: skip a step with non-finite loss/gradients (never fires otherwise)
                    o.zero_grad()
                nan_skips += 1
                continue
            for o in opts:
                o.step()
            if a.method == "dsanet":
                sch_r.step()
            tot_l["l1"] += float(loss1); tot_l["l2"] += float(loss2)
        sch.step()
        hist.append({**{k: v / max(i + 1, 1) for k, v in tot_l.items()}, "nan_skips": nan_skips})
        print(f"epoch {e + 1} {hist[-1]} {time.time() - t0:.0f}s", flush=True)
    torch.save(net.state_dict(), od / "model.pth")
    # ---- scoring (official inference logic) ----
    net.eval()
    p1, p2 = {}, {}
    with torch.no_grad():
        for r in read_split(a.ds, "test"):
            f = np.asarray(np.load(feat_path(a.ds, "clip", "test", r["video"]))[:, int(r.get("crop_test", 0))], np.float32)
            T = f.shape[0]; parts = [f]
            if a.audio:
                parts.append(align(np.load(feat_path(a.ds, "vggish", "test", r["video"]))[:, 0], T))
            feat = np.concatenate(parts, -1)
            if T < maxlen:
                xs, lens = tools.pad(feat, maxlen)[None], [T]
            else:
                n = T // maxlen + 1; xs, lens = [], []
                for k in range(n):
                    c = feat[k * maxlen:(k + 1) * maxlen]
                    lens.append(c.shape[0]); xs.append(tools.pad(c, maxlen) if c.shape[0] < maxlen else c)
                xs = np.stack(xs)
            xs = torch.from_numpy(np.asarray(xs, np.float32)).to(dev)
            lengths = torch.tensor(lens, dtype=torch.int64)
            mask = tools.get_batch_mask(lengths, maxlen).to(dev)
            _, l1, l2, _, _, _ = forward(a.method, net, xs, mask, prompt, lengths, args)
            l1 = l1.reshape(-1, l1.shape[-1])[:T]; l2 = l2.reshape(-1, l2.shape[-1])[:T]
            s2 = (1 - l2.softmax(-1)[:, 0]) if a.method == "vadclip" else (1 - tst.refine_scores_hierarchical(l1, l2, args.temp)[:, 0])
            p1[r["video"]] = torch.sigmoid(l1.squeeze(-1)).cpu().numpy()
            p2[r["video"]] = s2.cpu().numpy()
    meta = dict(method=a.method, ds=a.ds, seed=a.seed, audio=a.audio, teacher=a.teacher, w_teacher=a.w_teacher,
                protocol="official loss/opt/schedule, final iterate, no test selection")
    save_scores(od / f"scores_{a.ds}.npz", p1, head="prob1(binary)", **meta)
    save_scores(od / f"scores_{a.ds}_head2.npz", p2, head="prob2(align)", **meta)
    write_json(od / "train_log.json", dict(history=hist, sec=time.time() - t0), **meta)
    for h in ("_head2", ""):
        res = eval_file(od / f"scores_{a.ds}{h}.npz", a.ds, n_boot=a.n_boot)
        print(exp, h or "head1", {k: round(res[k], 4) for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")})


if __name__ == "__main__":
    main()
