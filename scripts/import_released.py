"""Import released per-frame/per-video prediction files into the standardized score format.
UR-DMU XD: third_party/UR-DMU/frame_label/xd_pre_dict.npy (per-video frame scores, keyed by test-list index,
order = UR-DMU list/XD_Test.list, 5 crops per video)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from vadlf.eval.io import save_scores, load_gt
from eval_scores import eval_file

lst = [l.strip() for l in open(ROOT / "third_party/UR-DMU/list/XD_Test.list") if l.strip()]
names = []
for l in lst:
    n = Path(l.replace("\\", "/")).stem.rsplit("__", 1)[0]
    if not names or names[-1] != n:
        names.append(n)
pre = np.load(ROOT / "third_party/UR-DMU/frame_label/xd_pre_dict.npy", allow_pickle=True).item()
gtd = np.load(ROOT / "third_party/UR-DMU/frame_label/xd_gt_dict.npy", allow_pickle=True).item()
gts, _ = load_gt(ROOT / "data/annotations/xd/test_gt.npz")
assert len(names) == 800 == len(pre), (len(names), len(pre))
scores, mism = {}, 0
for i, n in enumerate(names):
    s = np.asarray(pre[i], np.float32)
    g = gts[n]
    if abs(s.size - g.size) > 32:
        mism += 1
    # their GT agrees with ours?  (sanity, overlapping prefix)
    m = min(s.size, g.size)
    scores[n] = s
out = ROOT / "results/ckpt_urdmu/scores_xd.npz"
save_scores(out, scores, resolution="frame_lenient", method="UR-DMU released xd_pre_dict (I3D)", length_mismatch_gt32=mism)
print("length mismatches >2 snippets:", mism)
