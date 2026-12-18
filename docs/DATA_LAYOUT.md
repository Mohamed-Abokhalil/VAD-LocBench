# External data layout

Datasets, features, third-party code and checkpoints are not redistributed. Place them in `external/` inside the
repository (the default), or anywhere else and set `VAD_DATA_ROOT` to that folder. The code resolves the default from
its own location, so scripts work from any working directory. All other paths are relative to the repository root.

**Evaluating released scores needs none of this.** Download the GitHub Release assets and run
`python scripts/restore_assets.py --assets <folder>`; this restores the common-axis ground truth and the per-frame scores
of every detector (README, Section 5).

```
external/
  VadCLIP/                     git clone https://github.com/nwpu-zxr/VadCLIP
    data/UCFClipFeatures/      UCF-Crime CLIP ViT-B/16 features (download link in the VadCLIP README)
    data/XD-Violence/          XD-Violence CLIP features: XDTrainClipFeatures/, XDTestClipFeatures/ (VadCLIP README)
    list/                      shipped with VadCLIP: Temporal_Anomaly_Annotation.txt, annotations.txt, gt_ucf.npy, gt.npy,
                               {ucf,xd}_CLIP_rgb.csv, {ucf,xd}_CLIP_rgbtest.csv
    model/model_{ucf,xd}.pth   released checkpoints (VadCLIP README)
  DSANet/                      git clone https://github.com/lessiYin/DSANet
    model/model_{ucf,xd}.pth   released checkpoints (DSANet README)
  RTFM/                        git clone https://github.com/tianyu0207/RTFM
    list/                      shipped with RTFM: shanghai-i3d-{train,test}-10crop.list, test_frame_mask/, gt-sh.npy
    SH_Train_ten_crop_i3d/     ShanghaiTech I3D ten-crop features (download link in the RTFM README)
    SH_Test_ten_crop_i3d/
  CLIP-TSA/                    git clone https://github.com/joos2010kj/CLIP-TSA
    dataset/sh/features/       ShanghaiTech CLIP features (download link in the CLIP-TSA README)
  AnomalyCLIP/                 git clone https://github.com/lucazanella/AnomalyCLIP
    checkpoints/, datasets/    released checkpoints and per-frame CLIP features (AnomalyCLIP README)
  SETAS-VAD/                   code and released checkpoints from the SETAS-VAD authors (cited in the paper)
  datasets/
    UCF-Crime/Videos/          official UCF-Crime videos (https://www.crcv.ucf.edu/projects/real-world/); read only by
                               the VLM teacher (scripts/vlm_teacher.py)
    UCF-Crime/frames.pkl       per-video frame counts of the UCF-Crime test videos
    ShanghaiTech/GT_anomaly.pkl  per-video frame ground truth of the ShanghaiTech test videos
```

`frames.pkl` and `GT_anomaly.pkl` are only used by `src/vadlf/data/prepare.py` to rebuild the common-axis ground truth,
which it then checks against VadCLIP `gt_ucf.npy`/`gt.npy` and RTFM `gt-sh.npy`. The same ground truth is in the
Release asset `vadlf_gt.zip`.

Features downloaded by our scripts go to `data/raw/` inside the repository:

| Features | Source | Script |
|---|---|---|
| XD-Violence I3D (RGB) and VGGish (audio) | official page, https://roc-ng.github.io/XD-Violence/ | `scripts/dl_xd_feats.sh`, `scripts/dl_xd_i3d_loop.sh` |
| UCF-Crime I3D ten-crop (RTFM format) | https://huggingface.co/datasets/jinmang2/ucf_crime_tencrop_i3d_seg32 | `scripts/dl_ucf_i3d_hf.py` |
| UCA captions (UCF-Crime) | https://github.com/Xuange923/Surveillance-Video-Understanding | manual download to `data/raw/uca/` |
| Qwen3-VL-4B / 8B-Instruct (VLM teacher) | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct, https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct | `scripts/dl_vlm.py`, `scripts/dl_vlm8b.py` |

Official dataset pages: UCF-Crime https://www.crcv.ucf.edu/projects/real-world/, XD-Violence
https://roc-ng.github.io/XD-Violence/, ShanghaiTech Campus https://svip-lab.github.io/dataset/campus_dataset.html.
Third-party baselines (exact commits and patches): `patches/README.md`.
