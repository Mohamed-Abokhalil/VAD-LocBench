"""Single source of truth for the re-benchmark: which score files represent which detector.

Groups (comparison groups for tables and Holm families):
  V   visual-only        AV  audio-visual (VGGish)        VT  visual + VLM teacher at training time only
  R   reference (not a detector of the literature: video classifier, oracle)
Head convention (fixed before our results): VadCLIP UCF = binary head (scores_<ds>.npz), XD = text-aligned head
(scores_xd_head2.npz), matching the heads behind the published numbers; SETAS-VAD/DSANet heads are monotone transforms
of each other (identical ranking metrics).
Each entry: key -> dict(name, group, feat, src, files={ds: glob relative to results/}, cite)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

R = {
    # ---- released checkpoints -------------------------------------------------------------------------------------
    "vadclip": dict(name="VadCLIP", group="V", feat="CLIP-B", src="released", cite="wu2024vadclip",
                    files={"ucf": "ckpt_vadclip/scores_ucf.npz", "xd": "ckpt_vadclip/scores_xd_head2.npz"}),
    "dsanet": dict(name="DSANet", group="V", feat="CLIP-B", src="released", cite="yin2026dsanet",
                   files={"ucf": "ckpt_dsanet/scores_ucf.npz", "xd": "ckpt_dsanet/scores_xd.npz"}),
    "desc": dict(name="DeSC", group="V", feat="CLIP-B", src="released", cite="zheng2026desc",
                 files={"ucf": "ckpt_desc/scores_ucf.npz", "xd": "ckpt_desc/scores_xd.npz"}),
    "setas": dict(name="SETAS-VAD", group="V", feat="CLIP-B", src="released", cite="mahmoud2026setas",
                  files={"ucf": "ckpt_setas/scores_ucf.npz", "xd": "ckpt_setas/scores_xd_head2.npz"}),
    "anomalyclip": dict(name="AnomalyCLIP", group="V", feat="CLIP-B (frame)", src="released", cite="zanella2024delving",
                        files={"ucf": "ckpt_anomalyclip/scores_ucf.npz",   # XD: release lacks the 47 multi-label test videos
                               "sh": "ckpt_anomalyclip/scores_sh.npz"}),
    "urdmu": dict(name="UR-DMU", group="V", feat="I3D", src="released", cite="zhou2023urdmu",
                  files={"xd": "ckpt_urdmu/scores_xd.npz"}),
    "bnwvad": dict(name="BN-WVAD", group="V", feat="I3D", src="released", cite="zhou2024bnwvad",
                   files={"xd": "ckpt_bnwvad/scores_xd.npz"}),
    "pel4vad": dict(name="PEL4VAD", group="V", feat="I3D", src="released", cite="pu2024pel4vad",
                    files={"xd": "ckpt_pel4vad/scores_xd.npz"}),
    "hlnet": dict(name="HL-Net", group="AV", feat="I3D+VGGish", src="released", cite="wu2020xdviolence",
                  files={"xd": "ckpt_hlnet/scores_xd.npz"}),
    "macil": dict(name="MACIL-SD", group="AV", feat="I3D+VGGish", src="released", cite="yu2022modality",
                  files={"xd": "ckpt_macil/scores_xd.npz"}),
    "hypervd": dict(name="HyperVD", group="AV", feat="I3D+VGGish", src="released", cite="zhou2024learning",
                    files={"xd": "ckpt_hypervd/scores_xd.npz"}),
    "avadclip": dict(name="AVadCLIP", group="AV", feat="CLIP-B+Wav2CLIP", src="released", cite="wu2026avadclip",
                     files={"xd": "ckpt_avadclip/scores_xd.npz"}),
    # ---- retrained with official code (final iterate, no test-based selection) -----------------------------------------
    "rtfm": dict(name="RTFM$^\\dagger$", group="V", feat="I3D", src="retrained", cite="tian2021rtfm",
                 files={"ucf": "base_rtfm_ucf_i3d_s*/scores_ucf.npz", "sh": "base_rtfm_sh_i3d_s*/scores_sh.npz"}),
    "vadclip_rt": dict(name="VadCLIP$^\\dagger$", group="V", feat="CLIP-B", src="retrained", cite="wu2024vadclip",
                       files={"ucf": "plug_vadclip_ucf_plain_s*/scores_ucf.npz", "xd": "plug_vadclip_xd_plain_s*/scores_xd_head2.npz",
                              "sh": "plug_vadclip_sh_plain_s*/scores_sh.npz"}),
    "dsanet_rt": dict(name="DSANet$^\\dagger$", group="V", feat="CLIP-B", src="retrained", cite="yin2026dsanet",
                      files={"ucf": "plug_dsanet_ucf_plain_s*/scores_ucf.npz", "xd": "plug_dsanet_xd_plain_s*/scores_xd.npz",
                             "sh": "plug_dsanet_sh_plain_s*/scores_sh.npz"}),
    "refinevad": dict(name="RefineVAD$^\\dagger$", group="V", feat="CLIP-L+caption", src="retrained", cite="lee2026refinevad",
                      files={"ucf": "refine_ucf_s*/scores_ucf.npz", "xd": "refine_xd_s*/scores_xd.npz"}),
    "orthovad": dict(name="OrthoVAD$^\\dagger$", group="V", feat="CLIP-B", src="retrained", cite="orthovad2026",
                     files={"ucf": "ortho_ucf_s*/scores_ucf.npz", "sh": "ortho_sh_s*/scores_sh.npz"}),
    # ---- audio controls / teacher plug-ins ------------------------------------------------------------------
    "vadclip_av": dict(name="VadCLIP$^\\dagger$+audio", group="AV", feat="CLIP-B+VGGish", src="ours (control)", cite="wu2024vadclip",
                       files={"xd": "plug_vadclip_xd_av_s*/scores_xd_head2.npz"}),
    "dsanet_av": dict(name="DSANet$^\\dagger$+audio", group="AV", feat="CLIP-B+VGGish", src="ours (control)", cite="yin2026dsanet",
                      files={"xd": "plug_dsanet_xd_av_s*/scores_xd.npz"}),
    "vadclip_T": dict(name="VadCLIP$^\\dagger$+T", group="VT", feat="CLIP-B", src="ours (plug-in)", cite="wu2024vadclip",
                      files={"ucf": "plug_vadclip_ucf_T_s*/scores_ucf.npz", "xd": "plug_vadclip_xd_T_s*/scores_xd_head2.npz",
                             "sh": "plug_vadclip_sh_T_s*/scores_sh.npz"}),
    "dsanet_T": dict(name="DSANet$^\\dagger$+T", group="VT", feat="CLIP-B", src="ours (plug-in)", cite="yin2026dsanet",
                     files={"ucf": "plug_dsanet_ucf_T_s*/scores_ucf.npz", "xd": "plug_dsanet_xd_T_s*/scores_xd.npz",
                            "sh": "plug_dsanet_sh_T_s*/scores_sh.npz"}),
    # ---- ours ------------------------------------------------------------------------------------------------------------
    "lfmil": dict(name="LF-MIL", group="V", feat="CLIP-B", src="ours", cite=None,
                  files={"ucf": "lf_m0_ucf_s*/scores_ucf.npz", "xd": "lf_m0_xd_s*/scores_xd.npz", "sh": "lf_m0_sh_s*/scores_sh.npz"}),
    "lfmil_i3d": dict(name="LF-MIL (I3D)", group="V", feat="I3D", src="ours", cite=None,
                      files={"sh": "lf_m0i3d_sh_s*/scores_sh.npz"}),
    "lfmil_i3d_T": dict(name="LF-MIL (I3D)+T", group="VT", feat="I3D", src="ours", cite=None,
                        files={"sh": "lf_m1i3d_sh_s*/scores_sh.npz"}),
    "lfmil_lastiter": dict(name="LF-MIL (final iterate)", group="V", feat="CLIP-B", src="ours (control)", cite=None,
                           files={"ucf": "lf_m0last_ucf_s*/scores_ucf.npz", "xd": "lf_m0last_xd_s*/scores_xd.npz",
                                  "sh": "lf_m0last_sh_s*/scores_sh.npz"}),
    "lfmil_T8b": dict(name="LF-MIL+T (8B)", group="VT", feat="CLIP-B", src="ours (plug-in)", cite=None,
                      files={"ucf": "lf_m1b8_ucf_s*/scores_ucf.npz", "xd": "lf_m1b8_xd_s*/scores_xd.npz"}),
    "vadclip_T8b": dict(name="VadCLIP$^\\dagger$+T (8B)", group="VT", feat="CLIP-B", src="ours (plug-in)", cite="wu2024vadclip",
                        files={"ucf": "plug_vadclip_ucf_T8b_s*/scores_ucf.npz", "xd": "plug_vadclip_xd_T8b_s*/scores_xd_head2.npz"}),
    "dsanet_T8b": dict(name="DSANet$^\\dagger$+T (8B)", group="VT", feat="CLIP-B", src="ours (plug-in)", cite="yin2026dsanet",
                       files={"ucf": "plug_dsanet_ucf_T8b_s*/scores_ucf.npz", "xd": "plug_dsanet_xd_T8b_s*/scores_xd.npz"}),
    "lfmil_T": dict(name="LF-MIL+T", group="VT", feat="CLIP-B", src="ours", cite=None,
                    files={"ucf": "lf_m1_ucf_s*/scores_ucf.npz", "xd": "lf_m1_xd_s*/scores_xd.npz", "sh": "lf_m1_sh_s*/scores_sh.npz"}),
    "lfmil_av": dict(name="LF-MIL+audio", group="AV", feat="CLIP-B+VGGish", src="ours", cite=None,
                     files={"xd": "lf_m2_xd_s*/scores_xd.npz"}),
    "vlm_zeroshot": dict(name="Qwen3-VL-4B zero-shot", group="V", feat="raw frames", src="training-free", cite="bai2025qwen3vl",
                         files={"ucf": "vlm_testtime_ucf/scores_ucf.npz"}),
    "fusion_vlm_lfT": dict(name="VLM zero-shot + LF-MIL+T (rank mean)", group="VT", feat="raw frames+CLIP-B", src="ours (control)",
                           cite=None, files={"ucf": "fusion_vlm_lfT_ucf_s*/scores_ucf.npz"}),
    "lfmil_aud": dict(name="LF-MIL (audio only)", group="A", feat="VGGish", src="ours (control)", cite=None,
                      files={"xd": "lf_aud_xd_s*/scores_xd.npz"}),
    "lfmil_avT": dict(name="LF-MIL+audio+T", group="AV", feat="CLIP-B+VGGish", src="ours", cite=None,
                      files={"xd": "lf_m3_xd_s*/scores_xd.npz"}),
    # ---- references --------------------------------------------------------------------------------------------------------
    "videoclf": dict(name="Video classifier", group="R", feat="CLIP-B", src="reference", cite=None,
                     files={"ucf": "base_videoclf_ucf_clip_s*/scores_ucf.npz", "xd": "base_videoclf_xd_clip_s*/scores_xd.npz",
                            "sh": "base_videoclf_sh_clip_s*/scores_sh.npz"}),
}
LITERATURE = [k for k, v in R.items() if v["src"] in ("released", "retrained")]


def files(key, ds):
    pat = R[key]["files"].get(ds)
    if not pat:
        return []
    return sorted(p for p in (ROOT / "results").glob(pat))


def metrics_files(key, ds):
    return [p.with_name(p.stem.replace("scores", "metrics") + ".json") for p in files(key, ds)]
