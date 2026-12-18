"""Study of training choices (VALIDATION split only, 3 seeds) -> outputs/tables/study.tex.
Source: results/dev_sweeps/<sweep>.json (scripts/sweep.py, skip_test=true: the test set was never scored)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = [  # (sweep, variant, group, description)
    ("ucf_v4", "mil", "Reference", r"MIL (top-$k$), single test crop"),
    ("ucf_v5", "tta", "Reference", r"MIL + 10-crop test-time averaging (M0)"),
    ("ucf_v4", "base", "Factorization", r"$z_v+\beta\tilde L$, $\tilde L$ ranked to EMA teacher"),
    ("ucf_v6", "za", "Factorization", r"$z_v+\beta\,\mathrm{center}(a)$ (+TTA)"),
    ("ucf_v4", "cmil", "Within-video MIL", r"centered MIL on $\tilde L$"),
    ("ucf_v4", "res_c", "Scene removal", r"$\tilde L$ on $x_t-\bar x$"),
    ("ucf_v4", "res_l8", "Scene removal", r"$\tilde L$ on $x_t-\mathrm{avg}_{\pm 8}(x)$"),
    ("ucf_v5", "k4", "MIL variants", r"top-$k$ with $k=L/4$"),
    ("ucf_v5", "bneg", "MIL variants", r"bottom-30\% hard negatives"),
    ("ucf_v5", "pl", "MIL variants", r"pseudo-label self-training"),
    ("ucf_v7", "delta", "Input / capacity", r"$[x_t, x_t-x_{t-1}]$ input (+TTA)"),
    ("ucf_v7", "l4", "Input / capacity", r"4 layers (+TTA)"),
    ("ucf_v7", "ep20", "Input / capacity", r"20 epochs (+TTA)"),
    ("ucf_v8", "cropall_p1", "Resolution", r"full-resolution 256-snippet windows (+TTA)"),
    ("ucf_v9", "vr1", "External teacher", r"+ VLM within-video ranking, $\lambda{=}1$ (M1)"),
    ("ucf_v9", "vr2", "External teacher", r"+ VLM within-video ranking, $\lambda{=}2$"),
    ("ucf_v9", "fac_vr1", "External teacher", r"factorized, $\tilde L$ ranked to VLM teacher"),
]


def main():
    rows = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Group & Variant & Within & Macro & Micro & ev-mAP \\", r"\midrule"]
    for sw, var, grp, desc in STUDY:
        f = ROOT / f"results/dev_sweeps/{sw}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())["summary"].get(var)
        if not s:
            continue

        def c(k):
            if k not in s:
                return "--"
            return f"{100*s[k][0]:.1f}" + r"\,{\scriptsize$\pm$" + f"{100*s[k][1]:.1f}" + "}"
        rows.append(f"{grp} & {desc} & {c('val_within')} & {c('val_macro')} & {c('val_micro')} & {c('val_evmap')} " + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "outputs/tables/study.tex"
    out.write_text("% AUTO-GENERATED from results/dev_sweeps (validation split only)\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
