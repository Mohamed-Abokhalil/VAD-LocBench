"""Figures (vector PDF, column width 3.5 in, colour-blind-safe Okabe-Ito palette in a FIXED order per comparison group,
secondary encoding by marker shape). All data from results/ via registry.
  fig_teaser.pdf     pooled metric vs Within-AUROC for every detector, three datasets
  fig_perclass.pdf   per-class Macro-AUROC on UCF-Crime for selected detectors
  fig_cases.pdf      score curves on four UCF-Crime test videos (GT shaded)
  fig_tradeoff.pdf   plug-ins: pooled metric vs Macro-AUROC, base -> +T / +audio arrows
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import registry as reg  # noqa: E402
import make_tables as mt  # noqa: E402
from vadlf.eval.io import load_scores, load_gt, build_videos  # noqa: E402

OUT = ROOT / "outputs/figures"
PAL = {"V": "#0072B2", "AV": "#D55E00", "VT": "#009E73", "R": "#7F7F7F", "O": "#CC79A7"}
MARK = {"V": "o", "AV": "s", "VT": "^", "R": "x"}
GNAME = {"V": "visual-only", "AV": "audio-visual", "VT": "visual + VLM teacher", "R": "video classifier"}
# Style: sans-serif (Helvetica/Arial, as in the TikZ figures), recessive grey axes, y-grid only, direct labels.
plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "axes.linewidth": 0.6, "axes.edgecolor": "#555555", "axes.labelcolor": "#222222",
                     "xtick.color": "#555555", "ytick.color": "#555555", "xtick.labelcolor": "#222222",
                     "ytick.labelcolor": "#222222", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 7.5,
                     "legend.frameon": False, "pdf.fonttype": 42})
DSN = [("ucf", "UCF-Crime", "AUC"), ("xd", "XD-Violence", "AP"), ("sh", "ShanghaiTech", "AUC")]


OURS_CODE = {"lfmil": "LF-MIL", "lfmil_T": "+T", "lfmil_av": "+audio", "lfmil_avT": "+audio+T", "lfmil_i3d": "I3D",
             "lfmil_i3d_T": "I3D+T"}


def _place_labels(ax, pts, fig, avoid=(), obstacles=()):
    """Greedy collision-free placement of short labels with leader lines. pts: list of (x, y, text)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    taken = [a.get_window_extent(rend).expanded(1.1, 1.2) for a in avoid]
    from matplotlib.transforms import Bbox
    for x, y, _ in list(pts) + [(ox, oy, None) for ox, oy in obstacles]:   # keep labels off every marker
        px, py = ax.transData.transform((x, y))
        taken.append(Bbox.from_extents(px - 5, py - 5, px + 5, py + 5))
    cands = [(14, 8), (14, -9), (-16, 8), (-16, -9), (20, 0), (-22, 0), (0, 11), (0, -11), (22, 14), (22, -15),
             (-24, 14), (-24, -15), (30, 4), (-32, 4), (8, 20), (-8, -20), (0, 22), (0, -22), (34, -12),
             (-36, -12), (34, 14), (-36, 14), (12, 28), (-12, 28)]
    for x, y, txt in sorted(pts, key=lambda p: -p[1]):
        best = None
        for dx, dy in cands:
            a = ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6, fontweight="bold",
                            color="#222222",
                            ha="center", va="center", zorder=5,
                            arrowprops=dict(arrowstyle="-", lw=0.5, color="#444444", shrinkA=0, shrinkB=2))
            a.update_positions(rend)
            bb = matplotlib.text.Text.get_window_extent(a, rend).expanded(1.15, 1.3)   # text only, not the leader
            if not any(bb.overlaps(o) for o in taken) and ax.get_window_extent(rend).contains(bb.x0, bb.y0) \
                    and ax.get_window_extent(rend).contains(bb.x1, bb.y1):
                best = (a, bb)
                break
            a.remove()
        if best is None:   # fall back to the first candidate
            a = ax.annotate(txt, (x, y), xytext=cands[0], textcoords="offset points", fontsize=6, fontweight="bold",
                            ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="#444444"))
            best = (a, a.get_window_extent(rend))
        taken.append(best[1])


def teaser():
    """Fig. 1: direct labels for our models, shaded 'no localization' band, annotated video classifier."""
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3))
    groups = {"V": "visual-only detectors", "AV": "audio-visual detectors", "Z": "VLM at test time",
              "R": "video classifier (one score per video)", "O": "LF-MIL variants (ours)"}
    pal = dict(PAL, Z="#E69F00", O="#CC79A7")
    mark = dict(MARK, Z="D", O="*")
    todo = []
    for ax, (ds, name, mname) in zip(axs, DSN):
        lab, avoid, obst = [], [], []
        for k, v in reg.R.items():
            if v["src"].startswith("ours ("):
                continue
            s = mt.stats(k, ds)
            if not s:
                continue
            g = "O" if v["src"] == "ours" else ("Z" if v["src"] == "training-free" else v["group"])
            x, y = 100 * s["micro"][0], 100 * s["within_auroc"][0]
            obst.append((x, y))
            if g == "R":
                ax.scatter(x, y, s=40, c="#555555", marker="X", linewidths=0.4, edgecolors="white", zorder=5)
                avoid.append(ax.annotate("video classifier", (x, y), xytext=(-6, 6), textcoords="offset points", ha="right",
                                         va="bottom", fontsize=5.8, color="#444444", fontstyle="italic"))
                continue
            ax.scatter(x, y, s=46 if g == "O" else 20, c=pal[g], marker=mark[g], linewidths=0.5,
                       edgecolors="#222222" if g == "O" else "white", zorder=4 if g == "O" else 3, alpha=1 if g == "O" else 0.9)
            if g == "O" and k in OURS_CODE:
                lab.append((x, y, OURS_CODE[k]))
        ax.margins(x=0.12, y=0.14)
        lo, hi = ax.get_ylim(); ax.set_ylim(min(lo, 46), hi)
        ax.axhspan(ax.get_ylim()[0], 50, color="#EEEEEE", lw=0, zorder=0)
        ax.axhline(50, color="#999999", lw=0.6, ls="--", zorder=1)
        ax.set_title(name, loc="left"); ax.set_xlabel(f"pooled frame {mname} (%)")
        ax.grid(axis="y", color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.12 * (hi - lo))
        todo.append((ax, lab, avoid, obst))
    axs[0].set_ylabel("Within-AUROC (%)")
    axs[0].text(0.98, 0.02, "chance: no within-video ranking", transform=axs[0].transAxes, ha="right", va="bottom",
                fontsize=5.5, color="#777777")
    handles = [plt.Line2D([], [], ls="", marker=mark[g] if g != "R" else "X", markersize=6 if g == "O" else 4.5,
                          color=pal[g] if g != "R" else "#555555", markeredgecolor="#222222" if g == "O" else "white",
                          markeredgewidth=0.5, label=groups[g]) for g in ("V", "AV", "Z", "R", "O")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
    for ax, lab, avoid, obst in todo:   # place labels after the layout is final
        _place_labels(ax, lab, fig, avoid, obst)
    fig.savefig(OUT / "fig_teaser.pdf"); plt.close(fig)


def videos(key, ds):
    gts, gm = load_gt(ROOT / f"data/annotations/{ds}/test_gt.npz")
    fs = reg.files(key, ds)
    vs = []
    for f in fs:
        sc, sm = load_scores(f)
        vs.append({v.name: v for v in build_videos(sc, sm, gts, gm)})
    return vs


def perclass():
    keys = [("dsanet", "DSANet"), ("setas", "SETAS-VAD"), ("anomalyclip", "AnomalyCLIP"), ("lfmil", "LF-MIL"), ("lfmil_T", "LF-MIL+T")]
    cols = ["#0072B2", "#56B4E9", "#E69F00", "#CC79A7", "#009E73"]
    data = {}
    for k, _ in keys:
        vs = videos(k, "ucf")
        if not vs:
            continue
        per = {}
        for name, v in vs[0].items():
            if v.gt.any() and (v.gt == 0).any():
                a = np.mean([roc_auc_score(x[name].gt, x[name].scores) for x in vs])
                per.setdefault(v.cls, []).append(a)
        data[k] = {c: 100 * np.mean(a) for c, a in per.items()}
    classes = sorted(next(iter(data.values())))
    fig, ax = plt.subplots(figsize=(7.16, 1.9))
    w = 0.8 / len(data)
    for i, ((k, lab), c) in enumerate(zip([x for x in keys if x[0] in data], cols)):
        ax.bar(np.arange(len(classes)) + (i - len(data) / 2 + 0.5) * w, [data[k][cl] for cl in classes], w * 0.92, color=c,
               label=lab, edgecolor="white", linewidth=0.3)
    ax.axhline(50, color="#888888", lw=0.6, ls="--")
    ax.set_xticks(np.arange(len(classes))); ax.set_xticklabels(classes, rotation=25, ha="right")
    ax.set_ylabel("Macro-AUROC (%)"); ax.set_ylim(20, 100); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout(); fig.savefig(OUT / "fig_perclass.pdf"); plt.close(fig)


def cases():
    keys = [("videoclf", "video classifier", "#7F7F7F", ":"), ("dsanet", "DSANet", "#0072B2", "--"),
            ("lfmil_T", "LF-MIL+T", "#009E73", "-")]
    V = {k: videos(k, "ucf")[0] for k, *_ in keys}
    gts, _ = load_gt(ROOT / "data/annotations/ucf/test_gt.npz")
    mixed = [k for k, g in gts.items() if g.any() and (g == 0).any()]
    # deterministic choice: the 2 videos with the most within-video pairs + 2 where LF-MIL+T and DSANet disagree most
    w = {k: float(gts[k].sum()) * float((gts[k] == 0).sum()) for k in mixed}
    top = sorted(mixed, key=lambda k: -w[k])[:2]
    dis = sorted([k for k in mixed if k not in top], key=lambda k: -abs(roc_auc_score(V["lfmil_T"][k].gt, V["lfmil_T"][k].scores)
                                                                      - roc_auc_score(V["dsanet"][k].gt, V["dsanet"][k].scores)))[:2]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.6), sharey=True)
    allv = {k: np.concatenate([v.scores for v in V[k].values()]) for k in V}
    for ax, name in zip(axs, top + dis):
        g = gts[name]; t = np.arange(g.size) / 30.0
        ax.fill_between(t, 0, 1.02, where=g > 0, color="#F4B6B6", alpha=0.55, lw=0, step="mid", label="annotated event")
        for k, lab, c, ls in keys:
            s = V[k][name].scores
            r = np.searchsorted(np.sort(allv[k]), s) / allv[k].size   # dataset-level percentile rank
            ax.plot(t, r, color=c, ls=ls, lw=1.2 if k == "lfmil_T" else 0.9, label=lab, zorder=3 if k == "lfmil_T" else 2)
        ax.set_title(name.replace("_x264", ""), loc="left", fontsize=6.8); ax.set_xlabel("time (s)")
        ax.set_ylim(0, 1.02); ax.grid(axis="y", color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
    axs[0].set_ylabel("score (percentile)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(OUT / "fig_cases.pdf"); plt.close(fig)


def tradeoff():
    """Supplementary Fig. S3 (full width, larger text, collision-free labels)."""
    pairs = [("lfmil", "lfmil_T", "LF-MIL"), ("vadclip_rt", "vadclip_T", "VadCLIP"), ("dsanet_rt", "dsanet_T", "DSANet"),
             ("vadclip_rt", "vadclip_av", "VadCLIP"), ("dsanet_rt", "dsanet_av", "DSANet"), ("lfmil", "lfmil_av", "LF-MIL")]
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.7))
    todo = []
    for ax, (ds, name, mname) in zip(axs, DSN):
        lab, obst = {}, []
        for a, b, nm in pairs:
            sa, sb = mt.stats(a, ds), mt.stats(b, ds)
            if not (sa and sb):
                continue
            c = PAL["AV"] if b.endswith("_av") else PAL["VT"]
            x0, y0 = 100 * sa["micro"][0], 100 * sa["macro_auroc"][0]
            x1, y1 = 100 * sb["micro"][0], 100 * sb["macro_auroc"][0]
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.3, shrinkA=3, shrinkB=2))
            ax.scatter([x0], [y0], s=16, c="#444444", zorder=3)
            ax.scatter([x1], [y1], s=0)   # include the arrow head in the axis limits
            lab[(round(x0, 2), round(y0, 2))] = (x0, y0, nm)
            obst += [(x0 + f * (x1 - x0), y0 + f * (y1 - y0)) for f in np.linspace(0.15, 1, 7)]   # arrow body
        ax.set_title(name, loc="left", fontsize=8); ax.set_xlabel(f"pooled frame {mname} (%)", fontsize=7.5)
        ax.grid(color="#E3E3E3", lw=0.5); ax.set_axisbelow(True); ax.margins(0.18); ax.tick_params(labelsize=7)
        todo.append((ax, list(lab.values()), obst))
    axs[0].set_ylabel("Macro-AUROC (%)", fontsize=7.5)
    h = [plt.Line2D([], [], color=PAL["VT"], lw=1.3, label="+ VLM teacher"), plt.Line2D([], [], color=PAL["AV"], lw=1.3, label="+ audio"),
         plt.Line2D([], [], ls="", marker="o", color="#444444", label="detector without plug-in")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    for ax, lab, obst in todo:
        _place_labels(ax, lab, fig, obstacles=obst)
    fig.savefig(OUT / "fig_tradeoff.pdf"); plt.close(fig)

if __name__ == "__main__":
    for f in (teaser, perclass, cases, tradeoff):
        try:
            f(); print("ok", f.__name__)
        except Exception as ex:  # noqa
            print("FAILED", f.__name__, ex)


def perclass_xd():
    """Per-class Macro-AUROC on XD-Violence (class = first label code of the video), visual vs audio-visual detectors."""
    names = {"B1": "fighting", "B2": "shooting", "B4": "riot", "B5": "abuse", "B6": "car accident", "G": "explosion"}
    keys = [("dsanet", "DSANet (V)", "#0072B2"), ("lfmil", "LF-MIL (V)", "#56B4E9"), ("hypervd", "HyperVD (AV)", "#D55E00"),
            ("lfmil_av", "LF-MIL+audio (AV)", "#E69F00"), ("vadclip_av", "VadCLIP$^\dagger$+audio (AV)", "#F5C26B")]
    data = {}
    for k, _, _ in keys:
        vs = videos(k, "xd")
        if not vs:
            continue
        per = {}
        for name, v in vs[0].items():
            if v.gt.any() and (v.gt == 0).any():
                code = name.split("_label_")[-1].split("-")[0]
                a = np.mean([roc_auc_score(x[name].gt, x[name].scores) for x in vs])
                per.setdefault(names.get(code, code), []).append(a)
        data[k] = {c: 100 * np.mean(a) for c, a in per.items()}
    classes = [c for c in names.values() if all(c in d for d in data.values())]
    import json as _json
    (ROOT / "results/analysis").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/analysis/perclass_xd.json").write_text(_json.dumps(data, indent=1))
    fig, ax = plt.subplots(figsize=(7.16, 1.8))
    ks = [x for x in keys if x[0] in data]
    w = 0.8 / len(ks)
    for i, (k, lab, c) in enumerate(ks):
        ax.bar(np.arange(len(classes)) + (i - len(ks) / 2 + 0.5) * w, [data[k][cl] for cl in classes], w * 0.92, color=c,
               label=lab, edgecolor="white", linewidth=0.3)
    ax.axhline(50, color="#888888", lw=0.6, ls="--")
    ax.grid(axis="y", color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
    ax.set_xticks(np.arange(len(classes))); ax.set_xticklabels(classes); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Macro-AUROC (%)"); ax.set_ylim(30, 100); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.25), fontsize=6)
    fig.tight_layout(); fig.savefig(OUT / "fig_perclass_xd.pdf"); plt.close(fig)


if __name__ == "__main__":
    try:
        perclass_xd(); print("ok perclass_xd")
    except Exception as ex:  # noqa
        print("FAILED perclass_xd", ex)
