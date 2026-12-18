# Third-party baselines: upstream code, exact commits and our patches

Third-party code and weights are not redistributed. Clone each repository into `third_party/<Name>` at the commit below
(`git clone <url> third_party/<Name> && git -C third_party/<Name> checkout <commit>`), download the authors' released
checkpoints/features following their README, and apply the patch where one is listed. All our changes are marked
`[LF patch]` in the patched files.

| Detector (paper) | Upstream repository | Commit | How we used it | Patch |
|---|---|---|---|---|
| VadCLIP | https://github.com/nwpu-zxr/VadCLIP | c41067f07d252efcda18008bea367886070c33b0 | released checkpoints scored (`scripts/infer_clipvad.py`); retrained (VadCLIP†) | `VadCLIP/ucf_train.patch`, `VadCLIP/xd_train.patch` (full patched files: `VadCLIP/{ucf,xd}_train_lf.py`, copy into `third_party/VadCLIP/src/`) |
| DSANet | https://github.com/lessiYin/DSANet | eb335b23fd6f01810bcd176c948c10348764a504 | released checkpoints scored; retrained and plug-ins via `scripts/plugin_train.py` (model imported, code unmodified) | none |
| RTFM | https://github.com/tianyu0207/RTFM | 9df889cb573785240502038671f2877a2fa3734f | retrained (RTFM†) | `RTFM/main_lf.py` (new wrapper file, copy into `third_party/RTFM/`) |
| AnomalyCLIP | https://github.com/lucazanella/AnomalyCLIP | a86d6359e79dc4973b9f97b5d9aa5835c01d67d0 | released checkpoints scored (`scripts/run_anomalyclip.py`) | `AnomalyCLIP/lightning_logger_compat.patch` (PyTorch-Lightning ≥ 2 import only; `patch -p1` inside the clone) |
| DeSC | https://github.com/imzht/DeSC | f8df87cc42921a2bdf6df901d50f4520275df539 | released checkpoints scored (`scripts/run_desc.py`) | none |
| BN-WVAD | https://github.com/cool-xuan/BN-WVAD | 4fa3a5dfb139d5c97a0511016110f15058d7c235 | released checkpoint scored (`scripts/run_released_xd_i3d.py`) | none |
| PEL4VAD | https://github.com/yujiangpu20/PEL4VAD | eeb31f4ca10b805996fb39e5c395f1a8dc119096 | released checkpoint scored (`scripts/run_released_xd_i3d.py`) | none |
| UR-DMU | https://github.com/henrryzh1/UR-DMU | 40cfdf5f8bebbc3b59373935f9d6ca00e2f32bbc | released checkpoints / predictions (`scripts/import_released.py`) | none |
| HL-Net (XD-Violence) | https://github.com/Roc-Ng/XDVioDet | f846d8cfc454943ec165bd2489b71e7dc0a1064d | released checkpoint scored (`scripts/run_released_av.py`) | none |
| MACIL-SD | https://github.com/JustinYuu/MACIL_SD | c20943fd51ea7b0ed23e719f65fdfc82a35be530 | released checkpoint scored (`scripts/run_released_av.py`) | none |
| HyperVD | https://github.com/xiaogangpeng/HyperVD | b87b354cc49ccb89911ec1e9732b5ccab0401365 | released checkpoint scored (`scripts/run_released_av.py`) | none |
| AVadCLIP | https://github.com/RowanSu/AVadCLIP | d3f6e16c632a2b8c3549bfc0e71b4aec0157e090 | released checkpoint scored (`scripts/run_avadclip.py`) | none |
| RefineVAD | https://github.com/VisualScienceLab-KHU/RefineVAD | bfedc9e5bb2c171bf5a4b253a3fa51ec2ae13e47 | retrained with the official code (`scripts/run_refinevad.py`) | none |
| SETAS-VAD | code and checkpoints from the SETAS-VAD authors (see the paper's reference) | — | released checkpoints scored (`scripts/run_setas.py`) | none |

Patch details:
- VadCLIP `{ucf,xd}_train`: removed the periodic test-set evaluation, best-on-test checkpoint saving and the per-epoch
  reload of the best-on-test checkpoint; the final iterate is saved to `--model-path`. Everything else is the official
  training code.
- RTFM `main_lf.py`: wrapper around the official Model/train step; list files from `--rgb-list/--test-rgb-list` (the
  original Dataset hard-codes them), in-RAM feature cache, visdom stub, `np.int` alias for NumPy ≥ 1.24, `--seed`, no test
  evaluation, final iterate saved.
- AnomalyCLIP: `LightningLoggerBase` → `Logger` import for current PyTorch-Lightning; no functional change.
- DeSC / BN-WVAD / PEL4VAD / UR-DMU / HL-Net / MACIL-SD / HyperVD / AVadCLIP: not modified; inference re-implemented
  in the listed scripts following each repository's own test script.
