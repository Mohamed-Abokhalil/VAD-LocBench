# VAD-LocBench: do weakly supervised video anomaly detectors localize events?

Code, evaluation toolkit and results for the paper *"Do Weakly Supervised Video Anomaly Detectors Localize Events? A
Shortcut-Aware Protocol, a Re-Benchmark, and External Within-Video Evidence"* (submitted to IEEE TCSVT).

Pooled frame AUROC/AP on UCF-Crime, XD-Violence and ShanghaiTech is dominated by frame pairs from different videos
(fewer than 0.4% of the pairs come from the same video), so it mostly rewards video classification. This repository
contains:

- **`vadlf.eval`**: a shortcut-aware evaluation toolkit (per-video Within-/Macro-AUROC, calibration-free event mAP,
  deployment operating points, the WDR collapse statistic, a within-video shuffle test, paired two-level bootstrap with
  Holm correction) with a command-line interface, `vadlf-eval`;
- **LF-MIL** and the two **plug-ins** (VGGish audio, offline VLM-teacher distillation `L_T`) for LF-MIL, VadCLIP and
  DSANet;
- every script used for the re-benchmark of the published detectors, the validation-only training study, the
  significance tests, and the tables and figures of the paper;
- the **results JSON** of every run (`results/`), the dataset splits (`data/annotations/*/*.csv`, `data/lists/`) and
  the **caption-derived UCF-Crime validation labels** (`data/annotations/ucf/val_caption_labels.json`, rule in
  `docs/CAPTION_RULE.md`).

The per-frame scores of every evaluated detector (172 files) and of the training-free probes (15 files), and the
common-axis ground truth, are distributed as
GitHub Release assets (`vadlf_scores.zip`, `vadlf_gt.zip`, `MANIFEST.csv`) of this repository; see
[Released scores](#released-scores). Datasets, features, videos, third-party code and weights are not redistributed.

## 1. Installation

Tested on Windows 11 and Linux with Python 3.11, PyTorch 2.x (CUDA 12.8) and one RTX 4090.

```bash
conda env create -f environment.yml          # or: conda create -n vadlf python=3.11
conda activate vadlf
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-lock.txt         # exact versions used for the paper
pip install -e .                             # installs the vadlf package and the vadlf-eval command
pytest -q tests                              # toolkit unit tests
```

The evaluation toolkit alone needs only `numpy`, `scipy` and `scikit-learn` (`pip install -e .`).

All paths are relative to the repository. Datasets, features and third-party checkpoints go in `external/` inside the
repository (layout and download links: [`docs/DATA_LAYOUT.md`](docs/DATA_LAYOUT.md)); to keep them elsewhere, set
`VAD_DATA_ROOT` to that folder. Run scripts from the repository root.

## 2. Datasets (official sources)

| Dataset | Official source |
|---|---|
| UCF-Crime | https://www.crcv.ucf.edu/projects/real-world/ |
| XD-Violence | https://roc-ng.github.io/XD-Violence/ |
| ShanghaiTech Campus | https://svip-lab.github.io/dataset/campus_dataset.html |
| UCA (UCF-Crime captions) | https://github.com/Xuange923/Surveillance-Video-Understanding |

Weakly supervised splits of ShanghaiTech follow Zhong et al. (lists in `data/lists/`).

## 3. Features

We use the features released with the baselines, so that every detector sees identical inputs:

- **CLIP ViT-B/16** frame features for UCF-Crime and XD-Violence: the feature links in the VadCLIP README
  (https://github.com/nwpu-zxr/VadCLIP); ShanghaiTech CLIP features as distributed with CLIP-TSA
  (https://github.com/joos2010kj/CLIP-TSA).
- **I3D** ten-crop features for UCF-Crime and ShanghaiTech: the RTFM README (https://github.com/tianyu0207/RTFM);
  **I3D** and **VGGish** for XD-Violence: the XD-Violence page above. `scripts/dl_xd_feats.sh`,
  `scripts/dl_ucf_i3d_hf.py` and `scripts/dl_xd_i3d_loop.sh` automate these downloads.
- **VLM teacher**: Qwen3-VL-4B-Instruct / 8B-Instruct from Hugging Face (`scripts/dl_vlm.py`, `scripts/dl_vlm8b.py`);
  the teacher reads raw UCF-Crime / XD-Violence training videos.

Place the downloads under `external/` as described in [`docs/DATA_LAYOUT.md`](docs/DATA_LAYOUT.md), then build the standardized dataset format,
the common-axis ground truth and the validation splits:

```bash
cd src
python -m vadlf.data.prepare --ds ucf      # also asserts equality with the baselines' GT arrays
python -m vadlf.data.prepare --ds xd
python -m vadlf.data.prepare --ds sh
python -c "from vadlf.data.prepare import prep_ucf_i3d, prep_xd_vggish, prep_xd_i3d; prep_ucf_i3d(); prep_xd_vggish(); prep_xd_i3d()"
python -m vadlf.data.make_val              # validation splits (held-out training videos)
python -m vadlf.data.make_val_llm          # caption-derived UCF validation GT from val_caption_labels.json
for a in "ucf clip" "xd clip" "sh clip" "sh i3d" "ucf i3d" "xd vggish"; do set -- $a; python -m vadlf.data.cache --ds $1 --bb $2; done
cd ..
```

Third-party baselines: clone each repository at the commit listed in `patches/README.md` into `third_party/<Name>`
and apply the listed patch.

## 4. Reproducing the paper

### 4.1 Tables and figures from the shipped results (minutes, CPU only)

Every number in the paper is read from `results/**/*.json`. Generated LaTeX tables go to `outputs/tables/`, figures
to `outputs/figures/`.

| Paper item | Command | Output |
|---|---|---|
| Table II (re-benchmark), Table III (XD by modality), Table IV (plug-ins) | `python scripts/make_tables.py` | `bench.tex`, `av.tex`, `plugin.tex` |
| Supp. Tables S1 (reproduction), S2 (VadCLIP heads), S8 (efficiency), S9 (operating points), S10 (per-seed), S11 (significance) | `python scripts/make_tables.py` | `repro.tex`, `ops.tex`, `seeds.tex`, `vadclip_heads.tex`, `significance.tex`, `eff.tex` |
| Supp. Table S3 (training-choice study, validation only) | `python scripts/make_study_table.py` | `study.tex` |
| Supp. Tables S4 (probes), S6 (label quality) and all in-text numbers | `python scripts/make_macros.py` | `probes.tex`, `labelquality.tex`, `macros.tex` |
| Supp. Table S5 (teacher selection) | `python scripts/make_macros.py` (calls `make_macros_results.py`) | `teacher.tex` |
| Supp. Table S7 (cross-dataset transfer) | `python scripts/make_transfer_table.py` | `transfer.tex` |
| Remaining in-text macros (final runs, significance, efficiency, analyses) | `python scripts/make_macros_core.py && python scripts/make_macros_runs.py && python scripts/make_macros_analyses.py` | `macros_core.tex`, `macros_runs.tex`, `macros_analyses.tex` |
| Fig. 1 (pooled vs. Within-AUROC) | `python scripts/make_figures.py` | `fig_teaser.pdf` |
| Supp. Figs. S1–S3 (score curves, per-class XD, plug-in trade-off) | `python scripts/make_figures.py` (needs the released scores, §5) | `fig_cases.pdf`, `fig_perclass_xd.pdf`, `fig_tradeoff.pdf` |
| Fig. 2 (method overview, TikZ) | `pdflatex docs/figures/fig_method.tex` | `fig_method.pdf` |
| Significance tests behind Table S11 | `python scripts/holm.py` (needs the released scores, §5) | `results/significance/holm.json` |

### 4.2 Re-running the experiments (GPU)

Wall-clock times measured on one RTX 4090 (features cached in RAM; from our job logs). Steps marked "not timed"
were not logged.

| Step | Command | Time |
|---|---|---|
| LF-MIL, one seed (UCF-Crime CLIP) | `cd src && python -m vadlf.train.train_lf --config ../configs/lf_ucf.yaml --seed 0 --exp lf_m0_ucf_s0` | 2–4 min |
| LF-MIL final runs, all datasets × 5 seeds (+ audio on XD) | `bash scripts/queue_final_m0.sh` | 20 runs × 2–4 min |
| VLM teacher (Qwen3-VL-4B) on UCF-Crime training videos | `python scripts/vlm_teacher.py --split train_sub --only-anom --class-prompt` | ≈ 2.6 GPU-h |
| VLM teacher (Qwen3-VL-8B) + all 8B student runs | `bash scripts/queue_teacher8b.sh` | ≈ 7.7 GPU-h in total (teacher on UCF-Crime ≈ 1.1 h) |
| LF-MIL+T, 5 seeds | `bash scripts/queue_final_m1.sh` | 5 runs × 2–4 min |
| VadCLIP†/DSANet† with plug-ins, one seed | `bash scripts/queue_plugin.sh` | ≈ 8 min per run |
| Retrained baselines (VadCLIP†, RTFM†) | `bash scripts/queue_vadclip.sh && bash scripts/queue_rtfm.sh` | not timed |
| Released checkpoints of the literature detectors | see `scripts/infer_clipvad.py`, `run_desc.py`, `run_released_xd_i3d.py`, `run_released_av.py`, `run_avadclip.py`, `run_anomalyclip.py`, `run_setas.py`, `import_released.py` | not timed |
| VLM at test time (UCF-Crime test set, 10.3 h of video) | `python scripts/vlm_teacher.py --split test` (generic prompt), then `python scripts/eval_vlm_testtime.py` | ≈ 24 GPU-min |
| Training-choice study (validation only) | `python scripts/sweep.py --name ucf_v5 --config configs/lf_ucf.yaml --variant ...` (variant lists in `results/dev_sweeps/`) | about one LF-MIL run per variant × seed |
| Paired bootstrap + Holm for all families | `python scripts/holm.py` | not timed (CPU; per-pair results cached in `results/significance/pairs/`) |
| Evaluate one score file (UCF-Crime, no bootstrap) | `python scripts/eval_scores.py --scores ... --ds ucf --n-boot 0` | ≈ 10 s (CPU) |

The queue scripts serialize GPU jobs with a simple file lock (`scripts/gpu_lock.sh`) and are resumable.

## 5. Released scores

Download `vadlf_scores.zip`, `vadlf_gt.zip` and `MANIFEST.csv` from the GitHub Release of this repository into a
folder, then:

```bash
python scripts/restore_assets.py --assets <folder>   # scores -> results/<run>/, GT -> data/annotations/<ds>/ (SHA-256 checked)
python scripts/verify_release.py --ds xd --manifest <folder>/MANIFEST.csv
```

`verify_release.py` re-evaluates every released score file of a dataset and compares the point metrics with the shipped
`results/**/metrics_*.json` (expected: no differences).

## 6. The toolkit

Command line:

```bash
vadlf-eval --scores <folder of score .npz files> --gt data/annotations/xd/test_gt.npz --out leaderboard_xd
```

Python:

```python
from vadlf.eval import Video, evaluate, BootCache, paired_bootstrap
videos = [Video("v1", scores_v1, gt_v1, fps=30), Video("v2", scores_v2, gt_v2, fps=30)]   # frame-level arrays
res = evaluate(videos, n_boot=1000)   # micro/within/cross/macro AUROC, w, event mAP, operating points, WDR, CIs
print(res["within_auroc"], res["macro_auroc"], res["event_map_avg"], res["frame_recall@fpr0.01"])
p = paired_bootstrap(BootCache(videos_a), BootCache(videos_b))                         # paired video-level test
```

See `docs/TOOLKIT.md` for the score-file format and every metric.

## 7. Repository layout

```
src/vadlf/        toolkit (eval/), LF-MIL (models/, losses/, train/), data preparation (data/)
scripts/          experiments, baselines, analysis, significance, tables and figures
configs/          LF-MIL configurations
results/          results JSON of every run (metrics, training logs, significance, analyses)
data/             splits, lists, caption-derived validation labels (no videos or features)
patches/          upstream URLs, commits and patches of the third-party baselines
docs/             toolkit documentation, caption rule, Fig. 2 source
release_layout/   README and MANIFEST of the released score archive
outputs/          generated tables and figures
```

## Citation

If you use the toolkit, the scores or the validation labels, please cite:

```bibtex
@article{mahmoud2026vadlocbench,
  title   = {Do Weakly Supervised Video Anomaly Detectors Localize Events? A Shortcut-Aware Protocol, a Re-Benchmark, and External Within-Video Evidence},
  author  = {Mahmoud, Mohamed and Abdalla, Mahmoud and Kasem, Mahmoud SalahEldin and Kang, Hyun-Soo},
  journal = {Submitted to IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026}
}
```

## License

The code in this repository is released under the MIT License (see `LICENSE`). The caption-derived validation labels,
the released scores and the common-axis ground truth are derived from UCF-Crime, UCA, XD-Violence and ShanghaiTech and
from the released checkpoints of third-party detectors; use them under the terms of those datasets and projects
(research use). Third-party code, weights and datasets keep their own licenses and are not redistributed here.
