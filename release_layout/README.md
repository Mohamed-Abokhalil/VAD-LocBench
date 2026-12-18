# Score archive (distributed as GitHub Release assets of VAD-LocBench)

- `gt/<ds>_test_gt.npz`: common-axis frame ground truth (identical to VadCLIP `gt_ucf.npy`/`gt.npy`, RTFM `gt-sh.npy`).
- `scores/<ds>/<detector>/<run>.npz`: one array per test video (snippet or frame resolution, see `__meta__`).
- `MANIFEST.csv`: one row per file with detector, comparison group (V/AV/VT/R; P = training-free probe), features, source (released / retrained / ours), run id and SHA-256.
- `leaderboard.{csv,md}`: all metrics (mean over runs) generated from the results JSON.

Evaluate any folder: `vadlf-eval --scores release/scores/xd --gt release/gt/xd_test_gt.npz --out lb_xd`
