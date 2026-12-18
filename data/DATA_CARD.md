# DATA CARD (provenance, checksums, shapes) — created 2026-12-02

Read-only sources are referenced in `external` (see docs/DATA_LAYOUT.md). Downloads live in `data/raw/<name>/`.
Standardized outputs: `data/features/<ds>/<backbone>/{train,test}/<video>.npy` (float16, [T, crops, D]) and
`data/annotations/<ds>/` (lists, GT). Builders: `src/vadlf/data/prepare.py`, `cache.py`, `make_val.py`, `make_val_llm.py`.

## Ground truth (verified byte-identical to the legacy arrays used by published code)
| dataset | test videos (anom.) | frames | source | check |
|---|---|---|---|---|
| UCF-Crime | 290 (140) | 1,109,888 | VadCLIP Temporal_Anomaly_Annotation.txt, len = T_clip×16 | == VadCLIP gt_ucf.npy |
| XD-Violence | 800 (500) | 2,331,296 | VadCLIP annotations.txt (14 names with '.mp4' suffix normalised) | == VadCLIP gt.npy |
| ShanghaiTech (Zhong split) | 199 (44) | 142,912 | RTFM test_frame_mask, len = T_i3d×16 padded with last label | == RTFM gt-sh.npy |
Train: UCF 1610 (810 anom.), XD 3954 (1905), SH 238 (63). Sanity counts match the official splits.
w (within-pair fraction): 0.3884 / 0.0710 / 0.1397 % (results/toolkit_validation/).

## Features
| dataset | backbone | source | shape/dtype | notes |
|---|---|---|---|---|
| UCF | CLIP ViT-B/16 | `external/VadCLIP/data/UCFClipFeatures` (authors' release) | [T,10,512] f16 | test protocol crop 5 (upstream csv) |
| XD | CLIP ViT-B/16 | `external/VadCLIP/data/XD-Violence` | [T,10,512] f16 | test protocol crop 0 |
| SH | CLIP ViT-B/16 | `external/CLIP-TSA/dataset/sh/features` | [T,1,512] f16 | T equals RTFM I3D T for all 437 videos |
| SH | I3D R50 10-crop | `external/RTFM/SH_{Train,Test}_ten_crop_i3d` | [T,10,2048] f16 | official RTFM |
| UCF | I3D R50 10-crop (RTFM) | HF `jinmang2/ucf_crime_tencrop_i3d_seg32` @ `authors` (downloaded 2026-12-02) | test [T,10,2048]; train [32,10,2048] | test == local RTFM files (109/109 allclose); train == RTFM 32-segment pooling (283/283 comparable) |
| XD | VGGish | official OneDrive (roc-ng.github.io/XD-Violence), 2026-12-02 | [T,1,128] f16 | 4754 files; 466 padded by 1 step to T_clip |
| XD | I3D RGB 5-crop | official OneDrive (roc-ng.github.io/XD-Violence), 2026-12-02 | [T,5,1024] f16 | 4754 videos; T = T_clip (4288) or T_clip−1 (466) |

## Downloads (sha256)
| file | size | sha256 |
|---|---|---|
| data/raw/xd_i3d/i3d-features.zip | 41,176,272,748 B | 44a324094ae693d87dde2fdb1282cf42968ce6dec50cb379bff595af1db72d69 |
| data/raw/xd_vggish/vggish-features.zip | 241,788,389 B | ca414a0d849754e3a80bed672843e05670ce67b93ae9ee36c4fd1113f5865816 |
| data/raw/ucf_i3d_hf/test.zip | 5,704,494,592 B | 16be05bbb0f52d24ee929524b92fb5cd4a571a564bf121571dff7dc0e93e6cb2 (= HF LFS hash) |
| data/raw/ucf_i3d_hf/train.zip | 4,220,942,192 B | 642ff1e868e1291be32a31085a0c9e9b12444b45eebaa622d84396c41f7175f4 |
| data/raw/uca/UCFCrime_{Train,Val,Test}.json | 3.1 MB / 0.68 MB / 0.84 MB | 0df6a6e5… / f93720c9… / 8912bc02… (github.com/Xuange923/Surveillance-Video-Understanding) |
| data/raw/hf_models/Qwen3-VL-4B-Instruct | 8.9 GB | HF snapshot (Apache-2.0) |
| data/raw/desc_ckpt/*.pth | 4 × 704 MB | DeSC authors' Google Drive (in progress) |

## Validation-only annotations
- UCF val split (12% of training videos, seed 2026): `data/annotations/ucf/val.csv`; frame GT from UCA captions labelled per
  caption (`val_caption_labels.json`, rule documented inside); lexicon-based variant kept as `val_gt_lexicon.npz`.
- XD/SH val: video labels only (10% holdout).

## Licenses / usage
UCF-Crime, XD-Violence, ShanghaiTech: research use per the dataset owners. UCA annotations: per its GitHub repository.
Qwen3-VL: Apache-2.0. No data redistributed by this project.

## Not available
MSAD (access by application form; not obtained). UCF-Crime 1024-d I3D (Wu et al., SharePoint folder; needed for UR-DMU/PEL4VAD
on UCF). XD/SH raw videos (not on disk).
