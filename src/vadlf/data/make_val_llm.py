"""Build data/annotations/ucf/val_gt.npz from the caption-level labels in val_caption_labels.json
(UCA timestamps; validation only). Normal val videos get all-zero GT. Also reports agreement with
the lexicon-based val GT (val_gt_lexicon.npz)."""
import json
import numpy as np
from vadlf.utils import ROOT, read_split
from vadlf.data.make_val import load_uca, FPS_UCF, SNIP
from vadlf.eval.io import load_gt

lab = json.loads((ROOT / "data/annotations/ucf/val_caption_labels.json").read_text(encoding="utf-8"))
uca = load_uca()
rows = read_split("ucf", "val")
gts = {}
for r in rows:
    n = int(r["n_snip"]) * SNIP
    g = np.zeros(n, np.uint8)
    if int(r["label"]) == 1:
        e = uca[r["video"]]
        for i in lab[r["video"]]:
            st, en = e["timestamps"][i]
            g[max(0, int(round(st * FPS_UCF))):min(n, int(round(en * FPS_UCF)))] = 1
        assert g.sum() > 0, r["video"]
    gts[r["video"]] = g
order = [r["video"] for r in rows]
meta = dict(fps=FPS_UCF, snippet_len=SNIP, order=order, classes={r["video"]: r["cls"] for r in rows},
            source="UCA captions labelled per caption (val_caption_labels.json); VALIDATION ONLY")
tmp = ROOT / "data/annotations/ucf/val_gt.tmp.npz"
np.savez_compressed(tmp, __meta__=np.array(json.dumps(meta)), **gts)
tmp.replace(ROOT / "data/annotations/ucf/val_gt.npz")
lex, _ = load_gt(ROOT / "data/annotations/ucf/val_gt_lexicon.npz")
ious = []
for k in order:
    if gts[k].any():
        a, b = gts[k].astype(bool), lex[k].astype(bool)
        ious.append((a & b).sum() / max((a | b).sum(), 1))
anom = np.concatenate([gts[k] for k in order if gts[k].any()])
res = dict(n_val=len(order), n_anom=len(ious), pos_rate_in_anom=float(anom.mean()), iou_vs_lexicon_mean=float(np.mean(ious)))
(ROOT / "data/annotations/ucf/val_gt_report.json").write_text(json.dumps(res, indent=1))
print(res)
