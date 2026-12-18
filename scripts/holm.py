"""Paired video-level bootstrap for every pre-declared comparison, Holm-Bonferroni within each family.
Families (declared in the protocol section; one family per dataset x metric x comparison type):
  vis   : LF-MIL            vs each visual-only literature detector (released + retrained)
  av    : LF-MIL+audio      vs each audio-visual literature detector (XD)
  audio : X+audio vs X       for X in {VadCLIP†, DSANet†, LF-MIL}          (audio control, XD)
  teach : X+T vs X           for X in {LF-MIL, VadCLIP†, DSANet†}          (teacher plug-in, each dataset)
Metrics: micro (AUC; AP on XD), within_auroc, macro_auroc, event_map_avg. Two-level bootstrap: each resample draws videos
(same videos for both sides) and, independently, the seeds of each multi-seed family; XD/SH additionally report a
cluster bootstrap (source movie / camera scene) as a sensitivity analysis. Writes results/significance/holm.json
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import registry as reg  # noqa
from vadlf.eval import BootCache  # noqa
from vadlf.eval.io import load_scores, load_gt, build_videos  # noqa
from vadlf.utils import write_json  # noqa

B = 1000
METRICS = ["micro", "within_auroc", "macro_auroc", "event_map_avg"]
_cache = {}


def caches(key, ds):
    if (key, ds) not in _cache:
        gts, gm = load_gt(ROOT / f"data/annotations/{ds}/test_gt.npz")
        out = []
        for f in reg.files(key, ds):
            sc, sm = load_scores(f)
            out.append(BootCache(build_videos(sc, sm, gts, gm)))
        _cache[(key, ds)] = out
    return _cache[(key, ds)]


def avg_stats(cs, c, ds, seed_idx=None):
    ss = [cs[i].stats(c) for i in (seed_idx if seed_idx is not None else range(len(cs)))]
    r = {k: float(np.mean([q[k] for q in ss])) for k in ss[0]}
    r["micro"] = r["micro_ap"] if ds == "xd" else r["micro_auroc"]
    return r


def cluster_ids(names, ds):
    """Sensitivity analysis: XD videos cut from the same movie/source and SH videos of the same camera scene are
    correlated; UCF-Crime has no grouping (each video is its own cluster)."""
    if ds == "xd":
        key = [n.split("__")[0] for n in names]
    elif ds == "sh":
        key = [n.split("_")[0] for n in names]
    else:
        key = list(names)
    u = {k: i for i, k in enumerate(dict.fromkeys(key))}
    return np.array([u[k] for k in key])


def compare(a, b, ds, cluster=False):
    ca, cb = caches(a, ds), caches(b, ds)
    if not ca or not cb:
        return None
    n = len(ca[0].names)
    assert all(x.names == ca[0].names for x in ca + cb)
    one = np.ones(n)
    obs_a, obs_b = avg_stats(ca, one, ds), avg_stats(cb, one, ds)
    rng = np.random.default_rng(0)
    cid = cluster_ids(ca[0].names, ds); ncl = cid.max() + 1
    d = {m: [] for m in METRICS}
    for _ in range(B):
        if cluster:
            cc = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl).astype(float)
            c = cc[cid]
        else:
            c = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        # two-level bootstrap: resample videos (or clusters) AND the seeds of each multi-seed family
        ia = rng.integers(0, len(ca), len(ca)); ib = rng.integers(0, len(cb), len(cb))
        sa, sb = avg_stats(ca, c, ds, ia), avg_stats(cb, c, ds, ib)
        for m in METRICS:
            d[m].append(sa[m] - sb[m])
    out = {}
    for m in METRICS:
        x = np.asarray(d[m])
        k_le, k_ge = int(np.sum(x <= 0)), int(np.sum(x >= 0))
        # two-sided bootstrap p with the (k+1)/(B+1) correction (never exactly 0)
        out[m] = dict(delta=obs_a[m] - obs_b[m], ci=[float(np.quantile(x, .025)), float(np.quantile(x, .975))],
                      p=float(min(1.0, 2 * min(k_le + 1, k_ge + 1) / (B + 1))), k_le=k_le, k_ge=k_ge, B=B,
                      n_a=len(ca), n_b=len(cb))
    return out


@functools.lru_cache(maxsize=None)
def _file_sig(f):
    """Hash of the score arrays of one file (metadata excluded): identical on every machine and after re-download."""
    import hashlib
    d = np.load(f, allow_pickle=False)
    h = hashlib.sha1()
    for k in sorted(d.files):
        if k != "__meta__":
            h.update(k.encode()); h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


def _sig(a, b, ds):
    """Cache key: comparison + the content of the score files used (so reruns only recompute changed comparisons)."""
    import hashlib
    fs = [_file_sig(str(f)) for f in reg.files(a, ds)] + ["|"] + [_file_sig(str(f)) for f in reg.files(b, ds)]
    return hashlib.sha1(("\n".join(fs) + f"\nB={B}").encode()).hexdigest()[:16]


def compare_cached(args):
    a, b, ds = args
    cdir = ROOT / "results/significance/pairs"
    cdir.mkdir(parents=True, exist_ok=True)
    cf = cdir / f"{a}__{b}__{ds}__{_sig(a, b, ds)}.json"
    if cf.exists():
        return (a, b, ds), json.loads(cf.read_text())
    r = compare(a, b, ds)
    if r and ds in ("xd", "sh"):
        rc = compare(a, b, ds, cluster=True)
        for m in METRICS:
            r[m]["p_cluster"] = rc[m]["p"]; r[m]["ci_cluster"] = rc[m]["ci"]
    if r:
        cf.write_text(json.dumps(r))
    return (a, b, ds), r


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def main():
    fams = []
    vis_lit = [k for k in reg.LITERATURE if reg.R[k]["group"] == "V"]
    av_lit = [k for k in reg.LITERATURE if reg.R[k]["group"] == "AV"]
    for ds in ("ucf", "xd", "sh"):
        fams.append(("vis", ds, [("lfmil", b) for b in vis_lit]))
        fams.append(("teach", ds, [("lfmil_T", "lfmil"), ("lfmil_i3d_T", "lfmil_i3d"), ("vadclip_T", "vadclip_rt"),
                                   ("dsanet_T", "dsanet_rt")]))
    fams.append(("av", "xd", [("lfmil_av", b) for b in av_lit]))
    fams.append(("audio", "xd", [("vadclip_av", "vadclip_rt"), ("dsanet_av", "dsanet_rt"), ("lfmil_av", "lfmil")]))
    fams.append(("avT", "xd", [("lfmil_avT", b) for b in av_lit]))
    fams.append(("teachAV", "xd", [("lfmil_avT", "lfmil_av")]))
    # additional families (declared before their results were computed)
    fams.append(("zs", "ucf", [("vlm_zeroshot", b) for b in ("lfmil_T", "vadclip_T", "dsanet_T")]))
    fams.append(("fuse", "ucf", [("fusion_vlm_lfT", "vlm_zeroshot"), ("fusion_vlm_lfT", "lfmil_T")]))
    for ds in ("ucf", "xd", "sh"):
        fams.append(("vislast", ds, [("lfmil_lastiter", b) for b in vis_lit]))
    # Qwen3-VL-8B teacher (declared before running)
    for ds in ("ucf", "xd"):
        fams.append(("teach8b", ds, [("lfmil_T8b", "lfmil"), ("vadclip_T8b", "vadclip_rt"), ("dsanet_T8b", "dsanet_rt")]))
        fams.append(("t8vs4", ds, [("lfmil_T8b", "lfmil_T"), ("vadclip_T8b", "vadclip_T"), ("dsanet_T8b", "dsanet_T")]))
    jobs = sorted({(a, b, ds) for _, ds, pairs in fams for a, b in pairs if reg.files(a, ds) and reg.files(b, ds)})
    from concurrent.futures import ProcessPoolExecutor
    import os
    with ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) - 2))) as ex:
        done = dict(ex.map(compare_cached, jobs))
    res = {}
    for fam, ds, pairs in fams:
        comps = {}
        for a, b in pairs:
            r = done.get((a, b, ds))
            if r:
                comps[(a, b)] = r
                print(fam, ds, a, "vs", b, {m: (round(100 * v["delta"], 2), round(v["p"], 4)) for m, v in r.items()}, flush=True)
        for m in METRICS:
            keys = list(comps)
            if not keys:
                continue
            adj = holm(np.array([comps[k][m]["p"] for k in keys]))
            for k, pa in zip(keys, adj):
                res[f"{k[0]}|{k[1]}|{ds}|{m if m != 'micro' else 'micro'}"] = dict(
                    family=f"{fam}/{ds}/{m}", family_size=len(keys), **comps[k][m], p_holm=float(pa), sig=bool(pa < 0.05))
    write_json(ROOT / "results/significance/holm.json", res, n_boot=B, note="paired video bootstrap, Holm within family")


if __name__ == "__main__":
    main()
