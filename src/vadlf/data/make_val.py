"""Create held-out validation splits from TRAINING videos (never from test).

UCF-Crime: stratified 12% of training videos per class. Anomalous val videos get frame-level
validation GT from UCA (CVPR'24) captions: a caption interval is marked anomalous if its sentence
matches the class lexicon below (fixed a priori, before looking at any agreement numbers).
This GT is used ONLY for model selection / early stopping, never as a training target.
XD-Violence / ShanghaiTech: stratified 10% video-level holdout (video labels only).

Outputs: data/annotations/<ds>/{train_sub,val}.csv, data/annotations/ucf/val_gt.npz,
         data/annotations/ucf/uca_lexicon_report.json
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SNIP = 16
FPS_UCF = 30.0

LEXICON = {
    "Abuse": r"\b(hit|hits|beat|beats|beating|beaten|kick|kicked|kicking|slap|slapped|punch|punched|push|pushed|abus\w*|drag\w*|threw|throw\w*|crush\w*|run over|ran over|knock\w*|struck|strik\w*|grab\w*|pull\w* .* hair|fell|fall\w*)\b",
    "Arrest": r"\b(arrest\w*|handcuff\w*|cuff\w*|subdu\w*|pinned|pin\w* (him|her|the man|the woman)|pressed .* (ground|car|wall)|detain\w*|search\w*|frisk\w*|took .* away|escort\w*|control\w*)\b",
    "Arson": r"\b(fire|fires|flame\w*|burn\w*|ignit\w*|lit|light\w* (up|the)|smok\w*|gasoline|petrol|blaz\w*)\b",
    "Assault": r"\b(hit|hits|beat|beats|beating|kick\w*|punch\w*|slap\w*|attack\w*|assault\w*|knock\w*|push\w*|struck|strik\w*|fell|fall\w*|stab\w*|grab\w*)\b",
    "Burglary": r"\b(break\w*|broke|pry|pried|smash\w*|climb\w*|sneak\w*|snuck|steal\w*|stole\w*|theft|burglar\w*|ransack\w*|rummag\w*|took (away|out)|carr\w* (away|out)|forc\w* open|kick\w* (open|the door))\b",
    "Explosion": r"\b(explo\w*|burst\w*|blast\w*|flash\w*|fire|flame\w*|smok\w*|dust|debris|bang)\b",
    "Fighting": r"\b(fight\w*|fought|hit|hits|punch\w*|kick\w*|beat\w*|wrestl\w*|scuffl\w*|brawl\w*|struck|strik\w*|push\w*|attack\w*|tussl\w*|grappl\w*)\b",
    "RoadAccidents": r"\b(hit|hits|crash\w*|collid\w*|collision|knock\w*|overturn\w*|run over|ran over|roll\w* over|flip\w*|bump\w*|struck|accident|smash\w*|rear-end\w*)\b",
    "Robbery": r"\b(rob\w*|gun\w*|knife|knives|pistol\w*|threat\w*|grab\w*|snatch\w*|point\w*|weapon\w*|took|steal\w*|stole\w*|forc\w*|demand\w*|hold\w* up|held up)\b",
    "Shooting": r"\b(shoot\w*|shot\w*|gun\w*|fir\w*|pistol\w*|rifle\w*)\b",
    "Shoplifting": r"\b(steal\w*|stole\w*|hid|hide\w*|hiding|conceal\w*|slipp?\w* .* (pocket|bag|clothes|coat|jacket|pants|trousers)|stuff\w*|put .* (pocket|bag|clothes|coat|jacket|pants|trousers|arms)|tuck\w*|shoplift\w*)\b",
    "Stealing": r"\b(steal\w*|stole\w*|took (away|out|off)|carr\w* (away|off)|drove away|pry|pried|unscrew\w*|remov\w*|theft|thief|break\w*|broke|smash\w*|rode away|ride away)\b",
    "Vandalism": r"\b(smash\w*|break\w*|broke|kick\w*|damag\w*|destroy\w*|threw|throw\w*|spray\w*|hit|hits|vandal\w*|kick\w*|knock\w* (over|down)|overturn\w*|tore|tear\w*|graffiti|scratch\w*)\b",
}


def load_uca():
    d = {}
    for f in ("UCFCrime_Train.json", "UCFCrime_Test.json", "UCFCrime_Val.json"):
        p = ROOT / "data/raw/uca" / f
        if p.exists():
            d.update(json.load(open(p, encoding="utf-8")))
    return d


def uca_gt(entry, cls, n_frames, fps=FPS_UCF):
    rx = re.compile(LEXICON[cls], re.I)
    g = np.zeros(n_frames, np.uint8)
    hits = 0
    for (st, en), sent in zip(entry["timestamps"], entry["sentences"]):
        if rx.search(sent):
            a, b = int(round(st * fps)), int(round(en * fps))
            g[max(a, 0):min(b, n_frames)] = 1
            hits += 1
    return g, hits


def _read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def _write(p, rows):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def make(ds: str, frac: float, seed: int = 2026):
    rng = np.random.default_rng(seed)
    rows = _read(ROOT / f"data/annotations/{ds}/train.csv")
    uca = load_uca() if ds == "ucf" else {}
    by_cls = {}
    for r in rows:
        by_cls.setdefault(r["cls"], []).append(r)
    val_names, val_gt, report = set(), {}, {"no_match": [], "not_in_uca": 0}
    for cls, rs in sorted(by_cls.items()):
        k = max(1, int(round(frac * len(rs))))
        if ds == "ucf" and r_is_anom(rs[0]):
            cand = [r for r in rs if r["video"] in uca]
            report["not_in_uca"] += len(rs) - len(cand)
            perm = rng.permutation(len(cand))
            chosen = 0
            for i in perm:
                if chosen >= k:
                    break
                r = cand[i]
                n_frames = int(r["n_snip"]) * SNIP
                g, hits = uca_gt(uca[r["video"]], cls, n_frames)
                if hits == 0 or g.sum() == 0:
                    report["no_match"].append(r["video"]); continue
                val_names.add(r["video"]); val_gt[r["video"]] = g; chosen += 1
        else:
            for i in rng.permutation(len(rs))[:k]:
                val_names.add(rs[i]["video"])
                if ds == "ucf":
                    val_gt[rs[i]["video"]] = np.zeros(int(rs[i]["n_snip"]) * SNIP, np.uint8)
    val = [r for r in rows if r["video"] in val_names]
    sub = [r for r in rows if r["video"] not in val_names]
    _write(ROOT / f"data/annotations/{ds}/val.csv", val)
    _write(ROOT / f"data/annotations/{ds}/train_sub.csv", sub)
    out = dict(ds=ds, n_val=len(val), n_val_abn=sum(r_is_anom(r) for r in val), n_train_sub=len(sub),
               n_train_sub_abn=sum(r_is_anom(r) for r in sub))
    if ds == "ucf":
        order = [r["video"] for r in val]
        meta = dict(fps=FPS_UCF, snippet_len=SNIP, order=order, classes={r["video"]: r["cls"] for r in val},
                    source="UCA captions matched by class lexicon (make_val.py); VALIDATION ONLY")
        tmp = ROOT / "data/annotations/ucf/val_gt.tmp.npz"
        np.savez_compressed(tmp, __meta__=np.array(json.dumps(meta)), **{k: val_gt[k] for k in order})
        tmp.replace(ROOT / "data/annotations/ucf/val_gt.npz")
        out.update(no_match=len(report["no_match"]), not_in_uca=report["not_in_uca"],
                   val_pos_rate_in_anom=float(np.mean(np.concatenate([val_gt[r["video"]] for r in val if r_is_anom(r)]))))
    (ROOT / f"data/annotations/{ds}/val_report.json").write_text(json.dumps(out, indent=1))
    return out


def r_is_anom(r):
    return int(r["label"]) == 1


def lexicon_agreement():
    """One-shot quality check of the a-priori lexicon on OFFICIAL TEST videos that UCA annotates
    (reported only; the lexicon is not modified based on it)."""
    from vadlf.eval.io import load_gt
    uca = load_uca()
    gts, meta = load_gt(ROOT / "data/annotations/ucf/test_gt.npz")
    ious, cov = [], 0
    for k, g in gts.items():
        cls = meta["classes"][k]
        if cls == "Normal" or k not in uca:
            continue
        cov += 1
        u, _ = uca_gt(uca[k], cls, g.size)
        inter = np.logical_and(u, g).sum(); union = np.logical_or(u, g).sum()
        ious.append(inter / union if union else 0.0)
    res = dict(n_test_anom_with_uca=cov, frame_iou_mean=float(np.mean(ious)), frame_iou_median=float(np.median(ious)))
    (ROOT / "data/annotations/ucf/uca_lexicon_report.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    print(make("ucf", 0.12))
    print(make("xd", 0.10))
    print(make("sh", 0.10))
    print(lexicon_agreement())
