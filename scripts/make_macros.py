"""LaTeX macros (outputs/tables/macros.tex) and small tables generated ONLY from results/**/*.json.
A missing input renders as \\textbf{??} (scripts/check_paper.py fails on it). Never type numbers by hand.
python scripts/make_macros.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs/tables"
sys.path.insert(0, str(ROOT / "scripts"))
M = {}
MISSING = []


def J(rel):
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def put(name, fn):
    try:
        v = fn()
        if v is None:
            raise ValueError("None")
        M[name] = v
    except Exception as ex:  # noqa
        M[name] = r"\textbf{??}"
        MISSING.append(f"{name}: {ex}")


def seeds(pattern, key):
    vals = [json.loads(Path(f).read_text())[key] for f in sorted(glob.glob(str(ROOT / pattern)))]
    if not vals:
        raise ValueError(f"no files {pattern}")
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals)


def metric_weighting():
    mw = J("results/analysis/metric_weighting.json")
    for ds, D in (("ucf", "UCF"), ("xd", "XD"), ("sh", "SH")):
        put(f"numneff{D}", lambda: f"{mw[ds]['neff']:.1f}")
        put(f"numnmix{D}", lambda: f"{mw[ds]['n_mixed']}")
        put(f"numtopfive{D}", lambda: pct(mw[ds]['top5_share'], 0))
        put(f"numseratio{D}", lambda: f"{mw[ds]['median_se_ratio']:.1f}")
        put(f"numseratioAn{D}", lambda: f"{mw[ds]['analytic_se_ratio']:.1f}")
        put(f"numrhoTopfive{D}", lambda: f"{mw[ds]['spearman_within_vs_wo_top5']:.2f}")
        put(f"numndet{D}", lambda: f"{mw[ds]['n_detectors']}")


def caption_quality():
    c = J("results/label_quality/caption_rule_agreement.json")
    put("numcapNvid", lambda: f"{c['n_anomalous_test_videos']}")
    put("numcapNonempty", lambda: f"{c['caption_rule']['n_nonempty']}")
    put("numcapFone", lambda: pct(c['caption_rule']['pooled']['f1']))
    put("numcapIoU", lambda: pct(c['caption_rule']['pooled']['iou']))
    put("numcapWholeFone", lambda: pct(c['whole_video']['pooled']['f1']))
    put("numcapAllFone", lambda: pct(c['all_captions']['pooled']['f1']))
    put("numcapLexFone", lambda: pct(c['lexicon_v1']['pooled']['f1']))
    put("numcapNfiles", lambda: f"{c['downstream_within']['n_score_files']}")
    put("numcapRhoWithin", lambda: f"{c['downstream_within']['spearman']:.2f}")
    put("numcapRhoMacro", lambda: f"{c['downstream_macro']['spearman']:.2f}")
    put("numcapRhoWithinCI", lambda: "[{:.2f}, {:.2f}]".format(*c['downstream_within']['spearman_ci']))
    put("numcapRhoMacroCI", lambda: "[{:.2f}, {:.2f}]".format(*c['downstream_macro']['spearman_ci']))
    put("numcapPermP", lambda: f"{max(c['downstream_within']['perm_p'], c['downstream_macro']['perm_p']):.4f}")
    put("numcapMadWithin", lambda: pct(c['downstream_within']['mean_abs_diff']))
    for t in (1, 2, 5):
        put(f"numcapPairW{['', 'One', 'Two', '', '', 'Five'][t]}", lambda: pct(c[f'pairwise_within_lt{t}pt']['agreement'], 0))
        put(f"numcapPairM{['', 'One', 'Two', '', '', 'Five'][t]}", lambda: pct(c[f'pairwise_macro_lt{t}pt']['agreement'], 0))
        put(f"numcapPairN{['', 'One', 'Two', '', '', 'Five'][t]}", lambda: str(c[f'pairwise_within_lt{t}pt']['n_pairs']))
    rows = [("Whole video", "whole_video"), ("Union of all captions", "all_captions"), ("Keyword lexicon", "lexicon_v1"),
            ("Caption rule (ours)", "caption_rule")]
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"Labels & Precision & Recall & F1 & IoU\\", r"\midrule"]
    for name, k in rows:
        p = c[k]["pooled"]
        L.append(f"{name} & {pct(p['precision'])} & {pct(p['recall'])} & {pct(p['f1'])} & {pct(p['iou'])}\\\\")
    L += [r"\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{Detector ranking vs.\\ official labels ({c['downstream_within']['n_score_files']} UCF-Crime detectors): "
          f"Spearman Within {c['downstream_within']['spearman']:.2f}, Macro {c['downstream_macro']['spearman']:.2f}}}\\\\",
          r"\bottomrule", r"\end{tabular}"]
    (TAB / "labelquality.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def probes():
    D = {"ucf": "UCF", "xd": "XD", "sh": "SH"}
    for ds in D:
        put(f"numprobeCmil{D[ds]}", lambda: pct(seeds(f"results/probe_cmil_{ds}_s*/metrics_{ds}.json", "within_auroc")[0]))
        put(f"numprobeResc{D[ds]}", lambda: pct(seeds(f"results/probe_resc_{ds}_s*/metrics_{ds}.json", "within_auroc")[0]))
        put(f"numprobeCmilFlip{D[ds]}", lambda: pct(1 - seeds(f"results/probe_cmil_{ds}_s*/metrics_{ds}.json", "within_auroc")[0]))
        sig = J(f"results/probe_test/{ds}_signals.json")
        put(f"numprobeKnn{D[ds]}", lambda: pct(sig["knn1"]["within_auroc"]))
        put(f"numprobeKnn{D[ds]}ci", lambda: f"[{pct(sig['knn1']['within_auroc_ci_lo'])}, {pct(sig['knn1']['within_auroc_ci_hi'])}]")
    rows = [("Trained: centred MIL", "cmil"), ("Trained: scene-residual MIL", "resc"), ("Trained: plain MIL (LF-MIL)", "m0"),
            ("Probe: nearest normal snippet", "knn1"), ("Probe: distance to video mean", "self_sal"),
            ("Probe: distance to local mean", "local_sal"), ("Probe: CLIP zero-shot", "zs")]
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Signal & UCF-Crime & XD-Violence & ShanghaiTech\\", r"\midrule"]
    for name, k in rows:
        cells = []
        for ds in D:
            try:
                if k in ("cmil", "resc", "m0"):
                    pat = f"results/lf_m0_{ds}_s*/metrics_{ds}.json" if k == "m0" else f"results/probe_{k}_{ds}_s*/metrics_{ds}.json"
                    w, _, n = seeds(pat, "within_auroc"); ma, _, _ = seeds(pat, "macro_auroc")
                    cells.append(f"{pct(w)} / {pct(ma)}")
                else:
                    s = J(f"results/probe_test/{ds}_signals.json")[k]
                    cells.append(f"{pct(s['within_auroc'])} / {pct(s['macro_auroc'])} [{pct(s['within_auroc_ci_lo'], 0)}, {pct(s['within_auroc_ci_hi'], 0)}]")
            except Exception:  # noqa
                cells.append(r"\textbf{??}"); MISSING.append(f"probes table {k} {ds}")
        L.append(f"{name} & " + " & ".join(cells) + r"\\")
        if k == "m0":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "probes.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def vlm():
    e = J("results/efficiency/heads.json")
    put("numvlmHours", lambda: f"{sum(v['gpu_hours'] for v in e['vlm_teacher'].values()):.1f}")


def main():
    metric_weighting(); caption_quality(); probes(); vlm()
    for extra in ("make_macros_results",):   # results-dependent macros live in a second module
        try:
            mod = __import__(extra)
            mod.run(M, MISSING, put, J, pct, seeds)
            mod.run_extra(M, MISSING, put, J, pct, seeds)
            mod.teacher_table(J, pct, TAB)
            mod.run_vclf(M, MISSING, put, J, pct, seeds)
            mod.run_gaps(M, MISSING, put, J, pct, seeds)
            mod.run_wdr_extra(M, MISSING, put, J, pct, seeds)
            mod.run_robust(M, MISSING, put, J, pct, seeds)
            mod.run_perclass(M, MISSING, put, J, pct, seeds)
            mod.run_avad(M, MISSING, put, J, pct, seeds)
            mod.run_teach(M, MISSING, put, J, pct, seeds)
            mod.run_tq(M, MISSING, put, J, pct, seeds)
            mod.run_xd_extra(M, MISSING, put, J, pct, seeds)
            mod.run_refine_note(M, MISSING, put, J, pct, seeds)
            mod.run_rc_robust(M, MISSING, put, J, pct, seeds)
            mod.run_zs_cost(M, MISSING, put, J, pct, seeds)
            mod.run_audio_src(M, MISSING, put, J, pct, seeds)
            mod.run_selection(M, MISSING, put, J, pct, seeds)
            mod.run_zs_cost2(M, MISSING, put, J, pct, seeds)
            mod.run_refine_excl(M, MISSING, put, J, pct, seeds)
            mod.run_human_check(M, MISSING, put, J, pct, seeds)
            mod.run_ranges(M, MISSING, put, J, pct, seeds)
            mod.run_teacher8b(M, MISSING, put, J, pct, seeds)
            mod.run_params(M, MISSING, put, J, pct, seeds)
        except ModuleNotFoundError:
            pass
    lines = ["% AUTO-GENERATED by scripts/make_macros.py from results/**/*.json — do not edit"]
    # missing values are NOT written: a reference to one is then an undefined control sequence and the build fails
    lines += [f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())
              if v != r"\textbf{??}"]
    (TAB / "macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(M)} macros, {len(MISSING)} missing")
    for m in MISSING:
        print("  MISSING", m)


if __name__ == "__main__":
    main()
