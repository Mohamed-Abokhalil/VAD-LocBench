"""LaTeX tables from results JSON via scripts/registry.py (never hand-typed).
  tables/bench.tex       re-benchmark (table*): per dataset Micro (AUC; AP on XD), Within, Macro, ev-mAP, Rec@1%FPR,
                         grouped by comparison group; best / second best marked within each group block
  tables/av.tex          XD-Violence audio-visual fairness table (visual-only vs +audio for the same detectors)
  tables/plugin.tex      teacher plug-in (with/without) for LF-MIL, VadCLIP, DSANet on each dataset, Holm-marked
  tables/repro.tex       published vs reproduced pooled numbers (released checkpoints)
Also writes the leaderboard (CSV + Markdown) to release/leaderboard_{csv,md}.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import registry as reg  # noqa

TAB = ROOT / "outputs/tables"
DS = [("ucf", "UCF-Crime"), ("xd", "XD-Violence"), ("sh", "ShanghaiTech")]
GROUPS = [("V", "Visual-only"), ("AV", "Audio--visual"), ("VT", "Visual, VLM teacher at training"),
          ("Z", "VLM at test time (zero-shot)"), ("R", "Reference")]


def grp(k):
    """Display group (the zero-shot VLM is its own group)."""
    return "Z" if reg.R[k]["src"] == "training-free" else reg.R[k]["group"]
COLS = [("micro", "AUC"), ("within_auroc", "Within"), ("macro_auroc", "Macro"), ("event_map_avg", "ev-mAP")]
# published pooled numbers, each checked 2026-12-03 against its source (used only in tables/repro.tex):
#  VadCLIP 88.02/84.51 (paper), DSANet 89.44/86.95 (official README), SETAS 88.47/86.08 (paper Tables 3-4),
#  AnomalyCLIP 86.36/78.51/98.07 (paper Tables 2-3, PDF in Survey/sources), HL-Net 78.64 (paper Fig. 5 / UR-DMU Table 2),
#  MACIL-SD 83.40 (README), HyperVD 85.67 (paper abstract), UR-DMU 81.66 (paper Table 2, RGB), BN-WVAD 84.93 (README),
#  PEL4VAD 85.59 (README), AVadCLIP 86.04 (paper Table I, RGB(ViT)+Audio; PDF in Survey/sources)
PUBLISHED = {("vadclip", "ucf"): 88.02, ("vadclip", "xd"): 84.51, ("dsanet", "ucf"): 89.44, ("dsanet", "xd"): 86.95,
             ("setas", "ucf"): 88.47, ("setas", "xd"): 86.08, ("anomalyclip", "ucf"): 86.36, ("anomalyclip", "sh"): 98.07,
             ("hlnet", "xd"): 78.64, ("macil", "xd"): 83.40, ("hypervd", "xd"): 85.67,
             ("urdmu", "xd"): 81.66, ("bnwvad", "xd"): 84.93, ("pel4vad", "xd"): 85.59,
             ("avadclip", "xd"): 86.04}


def stats(key, ds, files=None):
    mf = files if files is not None else [p for p in reg.metrics_files(key, ds) if p.exists()]
    if not mf:
        return None
    ms = [json.loads(p.read_text()) for p in mf]
    out = {"n": len(ms)}
    for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg", "frame_recall@fpr0.01",
              "false_alarms_per_hour@recall0.9", "wdr", "auc_a"):
        v = [m.get(k) for m in ms if m.get(k) is not None]
        if v:
            out[k] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
    out["micro"] = out["micro_ap"] if ds == "xd" else out["micro_auroc"]
    return out


def fmt(s, k, rank=None):
    if s is None or k not in s:
        return "--"
    m, sd = s[k]
    t = f"{100 * m:.1f}"
    if rank == 0:
        t = rf"\textbf{{{t}}}"
    elif rank == 1:
        t = rf"\underline{{{t}}}"
    return t


def bench():
    keys = [k for k, v in reg.R.items() if not v["src"].startswith("ours (")]
    S = {(k, ds): stats(k, ds) for k in keys for ds, _ in DS}
    L = [r"\begin{tabular}{@{}llc" + "cccc" * 3 + r"@{}}", r"\toprule",
         r"& & & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{n}}}" for _, n in DS) + r"\\",
         " ".join(rf"\cmidrule(lr){{{4 + 4 * i}-{7 + 4 * i}}}" for i in range(3)),
         r"Detector & Features & Src & " + " & ".join(
             " & ".join(("AP" if (c == "micro" and ds == "xd") else n) for c, n in COLS) for ds, _ in DS) + r"\\", r"\midrule"]
    for g, gname in GROUPS:
        gk = [k for k in keys if grp(k) == g and any(S[(k, ds)] for ds, _ in DS)]
        if not gk:
            continue
        L.append(rf"\multicolumn{{15}}{{@{{}}l}}{{\emph{{{gname}}}}}\\")
        ranks = {}
        for ds, _ in DS:
            for c, _ in COLS:
                # RefineVAD† on XD includes one failed seed (inverted cross-video ordering): never marked
                vals = [(round(100 * S[(k, ds)][c][0], 1), k) for k in gk if S[(k, ds)] and c in S[(k, ds)]
                        and (k, ds) not in {("refinevad", "xd")}]
                if len(vals) > 2 and g != "R":
                    distinct = sorted({v for v, _ in vals}, reverse=True)
                    for v, k in vals:   # marks only for unique top-two values at the displayed precision (no bold on ties)
                        if sum(1 for x, _ in vals if x == v) == 1 and v in distinct[:2]:
                            ranks[(k, ds, c)] = distinct.index(v)
        for k in gk:
            v = reg.R[k]
            src = {"released": "R", "retrained": "T", "ours": "O", "reference": "--", "training-free": "Z"}.get(v["src"], "")
            cite = rf"~\cite{{{v['cite']}}}" if v["cite"] else ""
            cells = [fmt(S[(k, ds)], c, ranks.get((k, ds, c))) for ds, _ in DS for c, _ in COLS]
            L.append(f"{v['name']}{cite} & {v['feat']} & {src} & " + " & ".join(cells) + r"\\")
            if k == "refinevad":   # XD-Violence mean without the seed whose cross-video ordering is inverted
                ok = [p for p in reg.metrics_files(k, "xd") if p.exists() and not p.parent.name.endswith("_s2")]
                sx = stats(k, "xd", files=ok)
                cells2 = ["--"] * 4 + [fmt(sx, c) for c, _ in COLS] + ["--"] * 4
                L.append(r"\quad excl.\ failed seed$^\ddagger$ & & T & " + " & ".join(cells2) + r"\\")
        L.append(r"\midrule")
    hw = []   # typical uncertainty: median 95% video-bootstrap CI half-width over the listed detectors
    for ds, _ in DS:
        for c, _ in COLS:
            key = ("micro_ap" if ds == "xd" else "micro_auroc") if c == "micro" else c
            ws = []
            for k in keys:
                for p in reg.metrics_files(k, ds):
                    if p.exists():
                        m = json.loads(p.read_text())
                        if f"{key}_ci_lo" in m:
                            ws.append(50 * (m[f"{key}_ci_hi"] - m[f"{key}_ci_lo"]))
            hw.append(rf"$\pm${np.median(ws):.1f}" if ws else "--")
    L.append(r"\multicolumn{3}{@{}l}{\emph{Median 95\% CI half-width}} & " + " & ".join(hw) + r"\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    (TAB / "bench.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    return S


def av():
    rows = [("VadCLIP$^\\dagger$", "vadclip_rt", "vadclip_av"), ("DSANet$^\\dagger$", "dsanet_rt", "dsanet_av"),
            ("LF-MIL", "lfmil", "lfmil_av")]
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"Detector & AP & Within & Macro & ev-mAP\\", r"\midrule",
         r"\multicolumn{5}{@{}l}{\emph{Released audio--visual detectors}}\\"]
    for k in ("hlnet", "macil", "hypervd", "avadclip"):
        s = stats(k, "xd")
        L.append(f"{reg.R[k]['name']}~\\cite{{{reg.R[k]['cite']}}} & " + " & ".join(fmt(s, c) for c in ("micro", "within_auroc", "macro_auroc", "event_map_avg")) + r"\\")
    L += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Same detector without / with VGGish (audio control, mean of seeds)}}\\"]
    for name, a, b in rows:
        sa, sb = stats(a, "xd"), stats(b, "xd")
        for lab, s in (("", sa), ("\\,+audio", sb)):
            L.append(f"{name}{lab} & " + " & ".join(fmt(s, c) for c in ("micro", "within_auroc", "macro_auroc", "event_map_avg")) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "av.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def plugin():
    rows = [("LF-MIL", "lfmil", "lfmil_T"), ("LF-MIL (I3D)", "lfmil_i3d", "lfmil_i3d_T"),
            ("VadCLIP$^\\dagger$", "vadclip_rt", "vadclip_T"), ("DSANet$^\\dagger$", "dsanet_rt", "dsanet_T")]
    sigp = ROOT / "results/significance/holm.json"
    holm = json.loads(sigp.read_text()) if sigp.exists() else {}
    L = [r"\begin{tabular}{@{}ll" + "ccc" * 3 + r"@{}}", r"\toprule",
         r"& & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}}}" for _, n in DS) + r"\\",
         " ".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(3)),
         r"Detector & & " + " & ".join("AUC/AP & Within & Macro" for _ in DS) + r"\\", r"\midrule"]
    for name, a, b in rows:
        variants = [("base", a), ("+T", b)]
        b8 = b + "8b"                       # Qwen3-VL-8B teacher (UCF-Crime, XD-Violence)
        if b8 in reg.R and any(stats(b8, ds) for ds, _ in DS):
            variants.append(("+T (8B)", b8))
        for lab, k in variants:
            cells = []
            for ds, _ in DS:
                s = stats(k, ds)
                for c in ("micro", "within_auroc", "macro_auroc"):
                    t = fmt(s, c)
                    if lab != "base" and holm.get(f"{k}|{a}|{ds}|{c}", {}).get("sig"):
                        t += r"\sig"
                    cells.append(t)
            L.append(f"{name if lab == 'base' else ''} & {lab} & " + " & ".join(cells) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (TAB / "plugin.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def repro(S):
    L = [r"\begin{tabular}{@{}llcc@{}}", r"\toprule", r"Detector & Dataset & Published & Ours\\", r"\midrule"]
    for (k, ds), pub in PUBLISHED.items():
        s = S.get((k, ds))
        L.append(f"{reg.R[k]['name']} & {dict(DS)[ds]} & {pub:.2f} & " + (f"{100 * s['micro'][0]:.2f}" if s else "--") + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "repro.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def leaderboard(S):
    out = ROOT / "release"; out.mkdir(exist_ok=True)
    hdr = ["detector", "group", "features", "source", "dataset", "n_seeds", "micro_auroc", "micro_ap", "within_auroc",
           "macro_auroc", "event_map_avg", "recall@1%fpr", "fa_per_hour@90%recall", "wdr"]
    rows = []
    for k, v in reg.R.items():
        for ds, _ in DS:
            s = stats(k, ds)
            if not s:
                continue
            g = lambda c, sc=100: f"{sc * s[c][0]:.2f}" if c in s else ""  # noqa: E731
            rows.append([v["name"].replace("$^\\dagger$", "†").replace("\\,", " "), v["group"], v["feat"], v["src"], ds, s["n"],
                         g("micro_auroc"), g("micro_ap"), g("within_auroc"), g("macro_auroc"), g("event_map_avg"),
                         g("frame_recall@fpr0.01"), g("false_alarms_per_hour@recall0.9", 1), g("wdr")])
    with open(out / "leaderboard.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    (out / "leaderboard.md").write_text("# Leaderboard (generated by scripts/make_tables.py from results JSON)\n\n" + "\n".join(md) + "\n", encoding="utf-8")


def main():
    S = bench(); av(); plugin(); repro(S); leaderboard(S)
    print("tables written")


if __name__ == "__main__":
    main()


OPS = [("frame_recall@fpr0.01", "Rec@1\%", 100, 1), ("event_recall@fpr0.01", "EvRec@1\%", 100, 1),
       ("false_alarms_per_hour@recall0.9", "FA/h@90\%", 1, 0), ("latency_median_s@fpr0.01", "Lat.\,(s)", 1, 1),
       ("wholevideo_event_map_avg", "WV-mAP", 100, 1), ("auc_a", "AUC$_A$", 100, 1), ("wdr", "WDR", 1, 2)]


def ops_and_seeds():
    """Supplementary: operating points per detector/dataset; per-seed main metrics for multi-seed families."""
    L = [r"\begin{tabular}{@{}ll" + "c" * len(OPS) + r"@{}}", r"\toprule", "Detector & Data & " + " & ".join(n for _, n, _, _ in OPS) + r"\\", r"\midrule"]
    for k, v in reg.R.items():
        for ds, dn in DS:
            mf = [p for p in reg.metrics_files(k, ds) if p.exists()]
            if not mf:
                continue
            ms = [json.loads(p.read_text()) for p in mf]
            cells = []
            for key, _, sc, nd in OPS:
                vals = [m[key] for m in ms if m.get(key) is not None and np.isfinite(m[key])]
                cells.append(f"{sc * np.mean(vals):.{nd}f}" if vals else "--")
            L.append(f"{v['name']} & {dn.split('-')[0]} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "ops.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    L = [r"\begin{longtable}{@{}llcccccc@{}}",
         r"\caption{Per-seed results of all multi-seed families (\%).}\label{s:TabSeeds}\\",
         r"\toprule", r"Detector & Data & seed & AUC & AP & Within & Macro & ev-mAP\\", r"\midrule", r"\endhead"]
    for k, v in reg.R.items():
        for ds, dn in DS:
            mf = [p for p in reg.metrics_files(k, ds) if p.exists()]
            if len(mf) < 2:
                continue
            for p in mf:
                m = json.loads(p.read_text())
                seed = p.parent.name.rsplit("_s", 1)[-1]
                L.append(f"{v['name']} & {dn.split('-')[0]} & {seed} & " + " & ".join(
                    f"{100 * m[c]:.1f}" for c in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc", "event_map_avg")) + r"\\")
    L += [r"\bottomrule", r"\end{longtable}"]
    (TAB / "seeds.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ops_and_seeds()


def eff():
    p = ROOT / "results/efficiency/heads.json"
    names = [("lfmil", "LF-MIL (1 crop)"), ("lfmil_tta", "LF-MIL (10-crop TTA)"), ("lfmil_av", "LF-MIL+audio (10 crops)"),
             ("vadclip", "VadCLIP"), ("vadclip_av", "VadCLIP+audio"), ("dsanet", "DSANet"), ("setas", "SETAS-VAD"),
             ("hlnet", "HL-Net (5 crops)"), ("macil", "MACIL-SD (5 crops)"), ("hypervd", "HyperVD (5 crops)"),
             ("clip_image", "CLIP ViT-B/16 image encoder (per frame)")]
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Model & Params (M) & GFLOPs & ms\\", r"\midrule"]
    if p.exists():
        e = json.loads(p.read_text())
        for k, n in names:
            r = e.get(k, {})
            if "params_total" in r:
                tr, to = r["params_trainable"] / 1e6, r["params_total"] / 1e6
                pr = f"{to:.2f}" if abs(tr - to) < 0.005 else (f"{to:.1f} (frozen)" if tr == 0 else f"{tr:.2f} / {to:.1f}")
                fl = "--" if r.get("flops_per_call") is None else f"{r['flops_per_call'] / 1e9:.2f}"
                L.append(f"{n} & {pr} & {fl} & {r['ms_per_call']:.1f}\\\\")
            else:
                L.append(f"{n} & -- & -- & --\\\\")
        L.append(r"\midrule")
        for ds, d in e.get("vlm_teacher", {}).items():
            L.append(f"VLM teacher, {ds.upper()} training videos & \multicolumn{{3}}{{c}}{{{d['gpu_hours']:.2f} GPU-h ({d['videos']} videos, once)}}\\\\")
    else:
        L.append(r"\multicolumn{4}{c}{pending}\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "eff.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    eff()


def vadclip_heads():
    """Supplement: VadCLIP-family runs scored with both heads (binary head1 / text-aligned head2)."""
    import glob
    L = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
         r"Run & Data & \multicolumn{3}{c}{binary head (AUC/AP, Within, Macro)} & \multicolumn{3}{c}{text-aligned head}\\", r"\midrule"]
    for var, lab in (("official", "VadCLIP, official code"), ("plain", "VadCLIP$^\dagger$ (harness)"), ("av", "+audio"), ("T", "+T")):
        for ds in ("ucf", "xd", "sh"):
            pat = f"results/base_vadclip_{ds}_s*" if var == "official" else f"results/plug_vadclip_{ds}_{var}_s*"
            h1 = sorted(glob.glob(str(ROOT / f"{pat}/metrics_{ds}.json")))
            h2 = sorted(glob.glob(str(ROOT / f"{pat}/metrics_{ds}_head2.json")))
            if not h1:
                continue
            key = "micro_ap" if ds == "xd" else "micro_auroc"
            cells = []
            for fs in (h1, h2):
                ms = [json.loads(Path(f).read_text()) for f in fs]
                cells += [f"{100 * np.mean([m[k] for m in ms]):.1f}" for k in (key, "within_auroc", "macro_auroc")]
            L.append(f"{lab} & {ds.upper()} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "vadclip_heads.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    vadclip_heads()


def significance():
    """Supplement: every Holm family (paired two-level video x seed bootstrap; cluster bootstrap where defined)."""
    h = json.loads((ROOT / "results/significance/holm.json").read_text())
    import registry as reg
    nm = lambda k: reg.R[k]["name"] if k in reg.R else k  # noqa: E731
    mlab = {"micro": "pooled", "within_auroc": "Within", "macro_auroc": "Macro", "event_map_avg": "ev-mAP"}
    L = [r"\begin{longtable}{@{}llllrrrl@{}}",
         r"\caption{All comparison families: difference $\Delta$ (points, A minus B), raw and Holm-corrected $p$ and"
         r" cluster-bootstrap $p$ (raw).}\label{s:TabSig}\\", r"\toprule",
         r"Family & Data & A vs.\ B & Metric & $\Delta$ & $p$ & $p_{\rm Holm}$ & $p_{\rm clu}$\\", r"\midrule", r"\endhead"]
    h = {k: v for k, v in h.items() if isinstance(v, dict) and "family" in v}
    for k, v in sorted(h.items(), key=lambda kv: (kv[1]["family"].split("/")[0], kv[1]["family"].split("/")[1], kv[0])):
        a, b, ds, m = k.split("|")
        pc = v.get("p_cluster")
        star = r"$^\ast$" if v["sig"] else ""
        fp = lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}"  # noqa: E731
        pcs = "--" if pc is None else fp(pc)
        fam = v["family"].split("/")[0]
        fam = fam + {"vis": "", "av": "", "teach": "", "zs": "$^{\\rm D}$", "fuse": "$^{\\rm D}$",
                     "vislast": "$^{\\rm D}$", "teach8b": "$^{\\rm D}$", "t8vs4": "$^{\\rm D}$"}.get(fam, "$^{\\rm P}$")
        L.append(f"{fam} & {ds.upper()} & {nm(a)} vs.~{nm(b)} & {mlab.get(m, m)} & {100 * v['delta']:+.2f} & "
                 f"{fp(v['p'])} & {fp(v['p_holm'])}{star} & {pcs}" + r"\\")
    L += [r"\bottomrule", r"\end{longtable}"]
    (TAB / "significance.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    significance()
