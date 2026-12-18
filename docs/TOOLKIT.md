# vadlf.eval — shortcut-aware evaluation for weakly supervised video anomaly detection

Install (from the repository root): `pip install -e .` → provides the `vadlf-eval` command and the `vadlf.eval` package
(dependencies: numpy, scipy, scikit-learn only).

```bash
vadlf-eval --scores my_runs/ --gt gt/ucf_test_gt.npz --n-boot 1000 --out leaderboard_ucf
```
evaluates every `*.npz` score file under `my_runs/` and writes `metrics_<stem>.json` next to each file plus
`leaderboard_ucf.csv` / `.md` (sorted by Macro-AUROC).

```python
from vadlf.eval import evaluate, paired_bootstrap, wdr
from vadlf.eval.io import load_scores, load_gt, build_videos
gts, gm = load_gt("gt/xd_test_gt.npz")
sc, sm = load_scores("scores_xd.npz")
res = evaluate(build_videos(sc, sm, gts, gm), n_boot=1000)
print(res["micro_ap"], res["within_auroc"], res["macro_auroc"], res["event_map_avg"], res["wdr"])
```

## File formats
Both formats are plain `numpy.savez` archives: one array per video (key = video name) plus a JSON string `__meta__`.

**Score file** (`save_scores(path, {video: array}, resolution="snippet", snippet_len=16, **meta)`)
- `resolution="snippet"` (default): one score per 16-frame snippet; repeated ×16 and truncated / edge-padded to the GT length.
- `resolution="frame"`: one score per frame; length must equal the GT length.
- Any extra metadata (method, checkpoint, seed, head) is stored in `__meta__` and copied into the metrics json.

**GT file** (`save_gt(path, {video: uint8 mask}, fps=..., order=[...], classes={video: class})`)
One 0/1 mask per test video on the common frame axis (normal videos all-zero). Video names:

| dataset | names | axis | frames | source |
|---|---|---|---|---|
| UCF-Crime | `Abuse028_x264` | n_snip×16, 30 fps | 1,109,888 | official temporal annotation, identical to VadCLIP `gt_ucf.npy` |
| XD-Violence | `Bad.Boys.1995__#01-11-55_01-12-40_label_G-B2-B6` (no `.mp4`) | n_snip×16, 24 fps | 2,331,296 | official `annotations.txt`, identical to VadCLIP `gt.npy` |
| ShanghaiTech | `01_0014` | n_snip×16 (RTFM axis) | 142,912 | Zhong et al. split, identical to RTFM `gt-sh.npy` |

The GT files are rebuilt from the official annotations by `python -m vadlf.data.prepare` (paths in `docs/DATA_LAYOUT.md`);
a copy is included in the score archive (`release/`).

## Metrics (all in [0,1]; see the paper for definitions)
Micro-AUROC / Micro-AP (pooled frames), Within / Cross AUROC and the within-pair fraction `w`
(Micro = w·Within + (1−w)·Cross, checked numerically), Macro-AUROC (mean per-video AUROC over mixed videos),
R_mean (video-mean retention), within-video shuffle drop, video-constant oracle, calibration-free event mAP
(percentile-rank thresholds, OIC proposal scores, NMS 0.5, tIoU 0.1–0.5), whole-video-interval stress test,
Recall@FPR / false alarms per hour / latency, WDR (label-free Within-video Dispersion Ratio), and exact
video-level bootstrap CIs and paired tests (`paired_bootstrap`).

## Tests
`python -m pytest -q` (22 tests: brute-force pair enumeration, sklearn agreement, decomposition identity, event metric
invariances, bootstrap, WDR invariance).
