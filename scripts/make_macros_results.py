"""Results-dependent macros for the paper (called by make_macros.py). Sources: registry + results JSON."""
import json
from pathlib import Path

import numpy as np

import registry as reg
import make_tables as mt

ROOT = Path(__file__).resolve().parents[1]


def run(M, MISSING, put, J, pct, seeds):
    S = lambda k, ds: mt.stats(k, ds)  # noqa: E731
    lit = [k for k in reg.LITERATURE if any(reg.metrics_files(k, ds) and all(p.exists() for p in reg.metrics_files(k, ds))
                                            for ds in ("ucf", "xd", "sh"))]
    lit_names = {reg.R[k]["name"].replace("$^\\dagger$", "") for k in lit}
    put("numnLit", lambda: str(len(lit_names)))
    # reproduction of published pooled numbers
    diffs = {}
    for (k, ds), pub in mt.PUBLISHED.items():
        s = S(k, ds)
        if s:
            diffs[(k, ds)] = abs(100 * s["micro"][0] - pub)
    put("numreproMaxDiff", lambda: f"{max(diffs.values()):.2f}")
    put("numreproHLNet", lambda: f"{100 * S('hlnet', 'xd')['micro'][0]:.2f}")
    # retrained vs released gap (pooled metric), over detectors with both
    gaps = []
    for rel, rt in (("vadclip", "vadclip_rt"), ("dsanet", "dsanet_rt")):
        for ds in ("ucf", "xd"):
            a, b = S(rel, ds), S(rt, ds)
            if a and b:
                gaps.append(100 * (a["micro"][0] - b["micro"][0]))
    put("numrtGapMin", lambda: f"{min(gaps):.1f}")
    put("numrtGapMax", lambda: f"{max(gaps):.1f}")
    put("numrtGapVadCLIPucf", lambda: f"{100 * (S('vadclip', 'ucf')['micro'][0] - S('vadclip_rt', 'ucf')['micro'][0]):.1f}")
    put("numrtGapVadCLIPxd", lambda: f"{100 * (S('vadclip', 'xd')['micro'][0] - S('vadclip_rt', 'xd')['micro'][0]):.1f}")
    # rank correlations
    rc = J("results/analysis/rank_corr.json")
    for ds, D in (("ucf", "ucf"), ("xd", "xd")):
        put(f"numrcMW{D}", lambda: f"{rc[ds]['micro_vs_within']['rho']:.2f}")
        put(f"numrcMW{D}ci", lambda: "[{:.2f}, {:.2f}]".format(*rc[ds]['micro_vs_within']['ci']))
        put(f"numrcMM{D}", lambda: f"{rc[ds]['micro_vs_macro']['rho']:.2f}")
        put(f"numrcWE{D}", lambda: f"{rc[ds]['within_vs_evmap']['rho']:.2f}")
        put(f"numrcN{D}", lambda: f"{len(rc[ds]['detectors'])}")
        put(f"numrcMWp{D}", lambda: ptxt(rc[ds]['micro_vs_within']['perm_p']))
        put(f"numrcMMp{D}", lambda: ptxt(rc[ds]['micro_vs_macro']['perm_p']))
        put(f"numrcMM{D}ci", lambda: "[{:.2f}, {:.2f}]".format(*rc[ds]['micro_vs_macro']['ci']))
    put("numrcMinP", lambda: f"{min(rc[ds][k]['perm_p'] for ds in ('ucf', 'xd') for k in ('micro_vs_within', 'micro_vs_macro')):.2f}")
    # AnomalyCLIP SH event mAP
    put("numacEvSH", lambda: pct(S("anomalyclip", "sh")["event_map_avg"][0]))
    # operating points over released visual detectors on UCF
    rel_ucf = [k for k in reg.LITERATURE if reg.R[k]["src"] == "released" and S(k, "ucf")]
    put("numfaMin", lambda: f"{min(S(k, 'ucf')['false_alarms_per_hour@recall0.9'][0] for k in rel_ucf):.0f}")
    put("numfaMax", lambda: f"{max(S(k, 'ucf')['false_alarms_per_hour@recall0.9'][0] for k in rel_ucf):.0f}")
    put("numrecMin", lambda: pct(min(S(k, 'ucf')['frame_recall@fpr0.01'][0] for k in rel_ucf)))
    put("numrecMax", lambda: pct(max(S(k, 'ucf')['frame_recall@fpr0.01'][0] for k in rel_ucf)))
    # audio-visual group
    for k, D in (("hlnet", "HL"), ("macil", "MACIL"), ("hypervd", "Hyper")):
        put(f"numavMacro{D}", lambda: pct(S(k, "xd")["macro_auroc"][0]))
        put(f"numavWithin{D}", lambda: pct(S(k, "xd")["within_auroc"][0]))
        put(f"numavAP{D}", lambda: pct(S(k, "xd")["micro"][0]))
    vis_xd = [k for k in reg.R if reg.R[k]["group"] == "V" and S(k, "xd")]
    put("numavMacroBestVis", lambda: pct(max(S(k, "xd")["macro_auroc"][0] for k in vis_xd)))
    rel_vis = [k for k in vis_xd if reg.R[k]["src"] == "released"]
    put("numavMacroBestVisRel", lambda: pct(max(S(k, "xd")["macro_auroc"][0] for k in rel_vis)))
    put("numavMacroRefine", lambda: pct(S("refinevad", "xd")["macro_auroc"][0]))
    holm = J("results/significance/holm.json") or {}
    for a, b, D in (("vadclip_av", "vadclip_rt", "VadCLIP"), ("dsanet_av", "dsanet_rt", "DSANet"), ("lfmil_av", "lfmil", "LF")):
        put(f"numaudDMacro{D}", lambda: f"{100 * (S(a, 'xd')['macro_auroc'][0] - S(b, 'xd')['macro_auroc'][0]):+.1f}")
        put(f"numaudDWithin{D}", lambda: f"{100 * (S(a, 'xd')['within_auroc'][0] - S(b, 'xd')['within_auroc'][0]):+.1f}")
        put(f"numaudDAP{D}", lambda: f"{100 * (S(a, 'xd')['micro'][0] - S(b, 'xd')['micro'][0]):+.1f}")
        put(f"numaudPMacro{D}", lambda: ptxt(holm[f"{a}|{b}|xd|macro_auroc"]["p_holm"]))
    # WDR
    w = J("results/analysis/wdr_all.json")
    for ds, D in (("ucf", "UCF"), ("xd", "XD"), ("sh", "SH")):
        put(f"numwdrRho{D}", lambda: f"{w[ds]['spearman_wdr_within']['rho']:.2f}")
    sel = J("results/wdr_selection/selection.json")
    put("numwdrValClip", lambda: f"{sel['runs']['wdr']['per_backbone']['clip']['mean_val_wdr']:.3f}")
    put("numwdrValIthreeD", lambda: f"{sel['runs']['wdr']['per_backbone']['i3d']['mean_val_wdr']:.3f}")
    for rule, R in (("wdr", "Sel"), ("vauc", "Vauc")):
        bb = sel["runs"][rule]["chosen_backbone"]
        for k, K in (("within_auroc", "Within"), ("macro_auroc", "Macro"), ("micro_auroc", "Micro")):
            put(f"numwdr{R}{K}", lambda: pct(seeds(f"results/wdr_selection/{rule}_{bb}_s*/metrics_sh.json", k)[0]))


def ptxt(p):
    return "$<$0.001" if p < 0.001 else f"={p:.3f}"


def run_extra(M, MISSING, put, J, pct, seeds):
    tq = J("results/analysis/teacher_quality.json")
    put("numshTeacherWithin", lambda: pct(tq["sh_W8_F4"]["within"]))
    put("numshTeacherWithinDec", lambda: pct(tq["sh_W8_F4_dec"]["within"]))


def teacher_table(J, pct, TAB):
    tq = J("results/analysis/teacher_quality.json")
    q = lambda k: tq[f"ucf_val/{k}"]  # noqa: E731
    rows = [("Prompt", "generic", "Qwen3-VL-4B-Instruct/W8_F4"), ("", "class-conditioned$^{*}$", "Qwen3-VL-4B-Instruct/W8_F4_cls"),
            ("Readout", "decoded yes/no", "Qwen3-VL-4B-Instruct/W8_F4_cls_dec"), ("", "probability-weighted$^{*}$", "Qwen3-VL-4B-Instruct/W8_F4_cls"),
            ("Window", "4 snippets", "Qwen3-VL-4B-Instruct/W4_F4_cls"), ("", "8 snippets$^{*}$", "Qwen3-VL-4B-Instruct/W8_F4_cls"),
            ("", "16 snippets", "Qwen3-VL-4B-Instruct/W16_F4_cls"),
            ("Model", "Qwen3-VL-4B$^{*}$", "Qwen3-VL-4B-Instruct/W8_F4_cls"), ("", "Qwen3-VL-8B", "Qwen3-VL-8B-Instruct/W8_F4_cls"),
            ("", "Qwen3-VL-8B, decoded", "Qwen3-VL-8B-Instruct/W8_F4_cls_dec")]
    L = [r"\begin{tabular}{@{}llcc@{}}", r"\toprule", r"Factor & Setting & Within & Macro\\", r"\midrule",
         r"\multicolumn{4}{@{}l}{\emph{Teacher alone, UCF-Crime validation (94 videos)}}\\"]
    for f, s, k in rows:
        L.append(f"{f} & {s} & {pct(q(k)['within'])} & {pct(q(k)['macro'])}\\\\")
    sw = J("results/dev_sweeps/ucf_v9.json")["summary"]
    L += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Distilled LF-MIL student, UCF-Crime validation (3 seeds)}}\\"]
    for lab, k in (("none (LF-MIL)", "mil"), (r"$\lambda_{\rm T}=0.5$", "vr05"), (r"$\lambda_{\rm T}=1^{*}$", "vr1"), (r"$\lambda_{\rm T}=2$", "vr2")):
        L.append(f"Weight & {lab} & {pct(sw[k]['val_within'][0])} & {pct(sw[k]['val_macro'][0])}\\\\")
    L += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Teacher alone, ShanghaiTech training videos (official masks)}}\\",
          f"Readout & decoded yes/no & {pct(tq['sh_W8_F4_dec']['within'])} & {pct(tq['sh_W8_F4_dec']['macro'])}\\\\",
          f" & probability-weighted$^{{*}}$ & {pct(tq['sh_W8_F4']['within'])} & {pct(tq['sh_W8_F4']['macro'])}\\\\",
          r"\bottomrule", r"\end{tabular}"]
    (TAB / "teacher.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def run_vclf(M, MISSING, put, J, pct, seeds):
    put("numvclfAPXD", lambda: pct(seeds("results/base_videoclf_xd_clip_s*/metrics_xd.json", "micro_ap")[0]))
    put("numoracleAPXD", lambda: pct(seeds("results/base_videoclf_xd_clip_s*/metrics_xd.json", "oracle_const_micro_ap")[0]))
    put("numbestAPXD", lambda: pct(max(mt_stats(k, "xd")["micro"][0] for k in reg.LITERATURE if reg.R[k]["src"] == "released" and mt_stats(k, "xd"))))
    put("numbestAUCUCF", lambda: pct(max(mt_stats(k, "ucf")["micro"][0] for k in reg.LITERATURE if reg.R[k]["src"] == "released" and mt_stats(k, "ucf"))))
    put("numbestAUCSH", lambda: pct(max(mt_stats(k, "sh")["micro"][0] for k in reg.LITERATURE if mt_stats(k, "sh"))))


def mt_stats(k, ds):
    return mt.stats(k, ds)


def run_gaps(M, MISSING, put, J, pct, seeds):
    put("numbestGapUCF", lambda: f"{float(M['numbestAUCUCF']) - float(M['numvclfUCF_v2']):.1f}" if 'numvclfUCF_v2' in M else
        f"{float(M['numbestAUCUCF']) - 100 * seeds('results/base_videoclf_ucf_clip_s*/metrics_ucf.json', 'micro_auroc')[0]:.1f}")
    put("numbestGapSH", lambda: f"{float(M['numbestAUCSH']) - 100 * seeds('results/base_videoclf_sh_clip_s*/metrics_sh.json', 'micro_auroc')[0]:.1f}")


def run_wdr_extra(M, MISSING, put, J, pct, seeds):
    def frac(bb):
        w = []
        for s in range(5):
            h = J(f"results/wdrsel_{bb}_sh_s{s}/train_log.json")["history"]
            w += [r["val_wdr"] for r in h]
        return f"{100 * sum(x < 0.10 for x in w) / len(w):.0f}"
    put("numwdrFracClip", lambda: frac("clip"))
    put("numwdrFracIthreeD", lambda: frac("i3d"))


def run_robust(M, MISSING, put, J, pct, seeds):
    r = J("results/robustness/missing_audio_xd.json")["mean"]
    put("numnoaudMacro", lambda: pct(r["macro_auroc"]))
    put("numnoaudWithin", lambda: pct(r["within_auroc"]))
    put("numnoaudAP", lambda: pct(r["micro_ap"]))


def run_perclass(M, MISSING, put, J, pct, seeds):
    d = J("results/analysis/perclass_xd.json")
    for c, C in (("shooting", "Shoot"), ("abuse", "Abuse"), ("riot", "Riot"), ("fighting", "Fight"), ("explosion", "Expl")):
        put(f"numpcLF{C}", lambda: f"{d['lfmil'][c]:.1f}")
        put(f"numpcLFAV{C}", lambda: f"{d['lfmil_av'][c]:.1f}")
        put(f"numpcD{C}", lambda: f"{d['lfmil_av'][c] - d['lfmil'][c]:+.1f}")


def run_avad(M, MISSING, put, J, pct, seeds):
    s = mt.stats("avadclip", "xd")
    put("numavAPAVad", lambda: pct(s["micro"][0]))
    put("numavMacroAVad", lambda: pct(s["macro_auroc"][0]))
    put("numavWithinAVad", lambda: pct(s["within_auroc"][0]))


def run_teach(M, MISSING, put, J, pct, seeds):
    """Plug-in deltas (X+T minus X) and Holm-corrected p-values per dataset/metric: numTd<M><X><DS>, numTp<M><X><DS>."""
    holm = J("results/significance/holm.json") or {}
    pairs = (("lfmil_T", "lfmil", "LF"), ("lfmil_i3d_T", "lfmil_i3d", "LFi"), ("vadclip_T", "vadclip_rt", "VadCLIP"), ("dsanet_T", "dsanet_rt", "DSANet"))
    mets = (("micro", "Micro"), ("within_auroc", "Within"), ("macro_auroc", "Macro"), ("event_map_avg", "Ev"))
    for a, b, X in pairs:
        for ds, D in (("ucf", "UCF"), ("xd", "XD"), ("sh", "SH")):
            sa, sb = mt.stats(a, ds), mt.stats(b, ds)
            for m, Mn in mets:
                put(f"numTd{Mn}{X}{D}", lambda: f"{100 * (sa[m][0] - sb[m][0]):+.1f}" if (sa and sb) else None)
                h = holm.get(f"{a}|{b}|{ds}|{m}")
                put(f"numTp{Mn}{X}{D}", lambda: ptxt(h["p_holm"]) if h else None)


def run_tq(M, MISSING, put, J, pct, seeds):
    tq = J("results/analysis/teacher_quality.json")
    q = lambda k: tq[f"ucf_val/{k}"]["within"]  # noqa: E731
    put("numtqDec", lambda: pct(q("Qwen3-VL-4B-Instruct/W8_F4_cls_dec")))
    put("numtqProb", lambda: pct(q("Qwen3-VL-4B-Instruct/W8_F4_cls")))
    put("numtqClsGain", lambda: f"{100 * (q('Qwen3-VL-4B-Instruct/W8_F4_cls') - q('Qwen3-VL-4B-Instruct/W8_F4')):.1f}")
    put("numtqEightGain", lambda: f"{100 * (q('Qwen3-VL-8B-Instruct/W8_F4_cls') - q('Qwen3-VL-4B-Instruct/W8_F4_cls')):.1f}")


def run_xd_extra(M, MISSING, put, J, pct, seeds):
    for key, D in (("lfmil_avT", "AVT"), ("lfmil_aud", "AudOnly"), ("lfmil_T", "LFT")):
        s = mt.stats(key, "xd")
        for m, Mn in (("micro", "AP"), ("within_auroc", "Within"), ("macro_auroc", "Macro"), ("event_map_avg", "Ev")):
            put(f"numxd{D}{Mn}", lambda: pct(s[m][0]) if s else None)
    holm = J("results/significance/holm.json") or {}
    for m, Mn in (("within_auroc", "Within"), ("macro_auroc", "Macro")):
        h = holm.get(f"lfmil_avT|hypervd|xd|{m}")
        put(f"numxdAVTvsHyperP{Mn}", lambda: ptxt(h["p_holm"]) if h else None)


def run_refine_note(M, MISSING, put, J, pct, seeds):
    m = J("results/refine_xd_s2/metrics_xd.json")
    put("numrefineXDsTwoMicro", lambda: pct(m["micro_auroc"]) if m else None)
    w = J("results/analysis/wdr_all.json")
    fam = {r["family"]: r for r in w["sh"]["families"]} if w else {}
    put("numwdrTestVadCLIPSH", lambda: f"{fam['plug_vadclip_sh_plain']['wdr']:.2f}")
    put("numwdrTestVadCLIPSHWithin", lambda: pct(fam['plug_vadclip_sh_plain']['within']))
    sh_ = J("results/robustness/audio_shuffle_xd.json")
    for mode, Mo in (("shift", "Shift"), ("cross", "Cross")):
        for m, Mn in (("within_auroc", "Within"), ("macro_auroc", "Macro"), ("micro_ap", "AP")):
            put(f"numaud{Mo}{Mn}", lambda: pct(sh_["mean"][mode][m]) if sh_ else None)
    zs = J("results/vlm_testtime_ucf/metrics_ucf.json")
    for m, Mn in (("micro_auroc", "AUC"), ("within_auroc", "Within"), ("macro_auroc", "Macro"), ("event_map_avg", "Ev")):
        put(f"numvlmZS{Mn}", lambda: pct(zs[m]) if zs else None)
    best = [mt.stats(k, "ucf") for k in ("lfmil_T", "vadclip_T", "dsanet_T")]
    put("numTMacroBestUCF", lambda: pct(max(s["macro_auroc"][0] for s in best if s)))


def run_rc_robust(M, MISSING, put, J, pct, seeds):
    rc = J("results/analysis/rank_corr.json")
    for ds, D in (("ucf", "ucf"), ("xd", "xd")):
        for k, K in (("micro_vs_within", "MW"), ("micro_vs_macro", "MM")):
            v = rc[ds][k]
            put(f"numrc{K}{D}loo", lambda: "{:.2f}--{:.2f}".format(*v["loo_range"]))
            put(f"numrc{K}{D}woRef", lambda: f"{v['wo_refinevad']:.2f}" if "wo_refinevad" in v else None)
            put(f"numrc{K}{D}vis", lambda: f"{v['visual_wo_refinevad']['rho']:.2f}" if "visual_wo_refinevad" in v else None)
        put(f"numrcNvis{D}", lambda: str(rc[ds]["micro_vs_within"]["visual_wo_refinevad"]["n"]))


def run_zs_cost(M, MISSING, put, J, pct, seeds):
    c = J("results/efficiency/vlm_testtime_cost.json")
    put("numvlmZSsecPerMin", lambda: f"{c['vlm_seconds_per_video_minute']:.1f}")
    put("numvlmZSrealtime", lambda: f"{60 / c['vlm_seconds_per_video_minute']:.0f}")
    put("numlfHeadMsPerMin", lambda: f"{1000 * c['lfmil_head_seconds_per_video_minute']:.1f}")
    fu = [J(f"results/fusion_vlm_lfT_ucf_s{s}/metrics_ucf.json") for s in range(5)]
    for m, Mn in (("micro_auroc", "AUC"), ("within_auroc", "Within"), ("macro_auroc", "Macro")):
        put(f"numfuse{Mn}", lambda: pct(sum(f[m] for f in fu) / len(fu)) if all(fu) else None)
    holm = J("results/significance/holm.json") or {}
    for a, b, D in (("vlm_zeroshot", "lfmil_T", "ZSvsLFT"), ("vlm_zeroshot", "vadclip_T", "ZSvsVadT"),
                    ("vlm_zeroshot", "dsanet_T", "ZSvsDsaT"), ("fusion_vlm_lfT", "vlm_zeroshot", "FUvsZS"),
                    ("fusion_vlm_lfT", "lfmil_T", "FUvsLFT")):
        for m, Mn in (("within_auroc", "Within"), ("macro_auroc", "Macro"), ("micro", "Micro")):
            h = holm.get(f"{a}|{b}|ucf|{m}")
            put(f"num{D}P{Mn}", lambda: ptxt(h["p_holm"]) if h else None)
            put(f"num{D}D{Mn}", lambda: f"{100 * h['delta']:+.1f}" if h else None)


def run_audio_src(M, MISSING, put, J, pct, seeds):
    a = J("results/analysis/audio_by_source_xd.json")
    put("numaudSrcNmovie", lambda: str(a["n"]["movie"]))
    put("numaudSrcNonline", lambda: str(a["n"]["online"]))
    vals = {s: [a[k][s]["delta"] for k in a if "|" in k] for s in ("movie", "online")}
    put("numaudSrcMovieMin", lambda: f"{100 * min(vals['movie']):.1f}")
    put("numaudSrcMovieMax", lambda: f"{100 * max(vals['movie']):.1f}")
    put("numaudSrcOnlineMin", lambda: f"{100 * min(vals['online']):.1f}")
    put("numaudSrcOnlineMax", lambda: f"{100 * max(vals['online']):.1f}")


def run_selection(M, MISSING, put, J, pct, seeds):
    import glob
    import numpy as np
    holm = J("results/significance/holm.json") or {}
    for ds, D, k in (("ucf", "UCF", "micro_auroc"), ("xd", "XD", "micro_ap"), ("sh", "SH", "micro_auroc")):
        for pre, P in (("lf_m0", "Sel"), ("lf_m0last", "Last")):
            fs = sorted(glob.glob(str(ROOT / f"results/{pre}_{ds}_s*/metrics_{ds}.json")))
            ms = [json.loads(Path(f).read_text()) for f in fs]
            for m, Mn in ((k, "Micro"), ("within_auroc", "Within"), ("macro_auroc", "Macro")):
                put(f"num{P}{Mn}{D}", lambda: pct(np.mean([x[m] for x in ms])) if ms else None)
        for fam, F in (("vis", "Sel"), ("vislast", "Last")):
            for m, Mn in (("within_auroc", "Within"), ("macro_auroc", "Macro")):
                r = [v for v in holm.values() if isinstance(v, dict) and v.get("family") == f"{fam}/{ds}/{m}"]
                put(f"num{F}Win{Mn}{D}", lambda: str(sum(1 for v in r if v["sig"] and v["delta"] > 0)) if r else None)
                put(f"num{F}Loss{Mn}{D}", lambda: str(sum(1 for v in r if v["sig"] and v["delta"] < 0)) if r else None)
                put(f"num{F}N{D}", lambda: str(len(r)) if r else None)


def run_zs_cost2(M, MISSING, put, J, pct, seeds):
    c = J("results/efficiency/vlm_testtime_cost.json")
    put("numlfEtoESecPerMin", lambda: f"{c['lfmil_tta10_end_to_end_seconds_per_video_minute']:.1f}")
    put("numfuseSecPerMin", lambda: f"{c['fusion_seconds_per_video_minute']:.1f}")
    put("numvlmOverLfEtoE", lambda: f"{c['ratio_vlm_over_lfmil_end_to_end']:.1f}")


def run_refine_excl(M, MISSING, put, J, pct, seeds):
    fs = [p for p in reg.metrics_files("refinevad", "xd") if p.exists()]
    ok = [p for p in fs if not p.parent.name.endswith("_s2")]
    for tag, files in (("All", fs), ("Excl", ok)):
        s = mt.stats("refinevad", "xd", files=files)
        for m, Mn in (("micro", "AP"), ("within_auroc", "Within"), ("macro_auroc", "Macro")):
            put(f"numrefineXD{tag}{Mn}", lambda: pct(s[m][0]) if s else None)


def run_human_check(M, MISSING, put, J, pct, seeds):
    """Filled only after the human check (human_check/human_check.csv) has been completed and scored."""
    h = J("results/label_quality/human_check_agreement.json")
    if h:
        put("numHumanN", lambda: str(h["n_checked"]))
        put("numHumanAgree", lambda: pct(h["frac_agree"]))
        put("numHumanIoU", lambda: pct(h["iou_mean"]))


def run_ranges(M, MISSING, put, J, pct, seeds):
    """Unsigned min/max of the audio-control and teacher deltas (for ranges such as '4.6--6.3 points')."""
    S = lambda k, ds: mt.stats(k, ds)  # noqa: E731
    aud = [100 * (S(a, "xd")["macro_auroc"][0] - S(b, "xd")["macro_auroc"][0])
           for a, b in (("vadclip_av", "vadclip_rt"), ("dsanet_av", "dsanet_rt"), ("lfmil_av", "lfmil"))]
    put("numaudMacroLo", lambda: f"{min(aud):.1f}")
    put("numaudMacroHi", lambda: f"{max(aud):.1f}")
    for ds, D in (("ucf", "UCF"), ("xd", "XD")):
        tm = [100 * (S(a, ds)["macro_auroc"][0] - S(b, ds)["macro_auroc"][0])
              for a, b in (("lfmil_T", "lfmil"), ("vadclip_T", "vadclip_rt"), ("dsanet_T", "dsanet_rt"))]
        put(f"numTMacroLo{D}", lambda: f"{min(tm):.1f}")
        put(f"numTMacroHi{D}", lambda: f"{max(tm):.1f}")


def run_teacher8b(M, MISSING, put, J, pct, seeds):
    """Qwen3-VL-8B teacher. numTEd<M><X><DS> = X+T8b minus X; numTEv<M><X><DS> = X+T8b minus X+T(4B); p: Holm."""
    holm = J("results/significance/holm.json") or {}
    for X, base, t4, t8 in (("LF", "lfmil", "lfmil_T", "lfmil_T8b"), ("VadCLIP", "vadclip_rt", "vadclip_T", "vadclip_T8b"),
                            ("DSANet", "dsanet_rt", "dsanet_T", "dsanet_T8b")):
        for ds, D in (("ucf", "UCF"), ("xd", "XD")):
            s8, sb, s4 = mt.stats(t8, ds), mt.stats(base, ds), mt.stats(t4, ds)
            for m, Mn in (("micro", "Micro"), ("within_auroc", "Within"), ("macro_auroc", "Macro")):
                put(f"numTEd{Mn}{X}{D}", lambda: f"{100 * (s8[m][0] - sb[m][0]):+.1f}" if (s8 and sb) else None)
                put(f"numTEv{Mn}{X}{D}", lambda: f"{100 * (s8[m][0] - s4[m][0]):+.1f}" if (s8 and s4) else None)
                h = holm.get(f"{t8}|{base}|{ds}|{m}"); h2 = holm.get(f"{t8}|{t4}|{ds}|{m}")
                put(f"numTEp{Mn}{X}{D}", lambda: ptxt(h["p_holm"]) if h else None)
                put(f"numTEvp{Mn}{X}{D}", lambda: ptxt(h2["p_holm"]) if h2 else None)
    g = J("results/efficiency/teacher8b_gpu.json")   # job timings of scripts/queue_teacher8b.sh
    if g:
        tsec = sum(r["seconds"] for r in g["jobs"] if r["step"].startswith("teacher8b_"))
        put("numTeacherEightGpuH", lambda: f"{tsec / 3600:.1f}")
    q = J("results/analysis/teacher_quality.json")
    put("numtqEightWithin", lambda: pct(q["ucf_val/Qwen3-VL-8B-Instruct/W8_F4_cls"]["within"]) if q else None)
    put("numtqFourWithin", lambda: pct(q["ucf_val/Qwen3-VL-4B-Instruct/W8_F4_cls"]["within"]) if q else None)


def run_params(M, MISSING, put, J, pct, seeds):
    j = J("results/lf_m0_ucf_s0/train_log.json")
    put("numparamsTotal", lambda: f"{j['n_params'] / 1e6:.2f}")
