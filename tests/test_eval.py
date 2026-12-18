import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, average_precision_score

from vadlf.eval import (Video, weighted_auroc, weighted_ap, rle, frame_metrics, decompose_auroc,
                        video_mean_retention, shuffle_test, video_constant_oracle, event_map,
                        operating_points, BootCache, paired_bootstrap, evaluate, f1_at_threshold)
from vadlf.eval.events import runs, tiou
from vadlf.eval.io import upsample


def rand_videos(seed=0, n=12, ties=True):
    rng = np.random.default_rng(seed)
    vids = []
    for i in range(n):
        T = int(rng.integers(20, 80))
        gt = np.zeros(T, int)
        if i % 3 != 0:  # anomalous
            a = int(rng.integers(0, T - 5)); b = int(rng.integers(a + 1, T + 1))
            gt[a:b] = 1
            if i % 4 == 0:
                gt[:] = 1  # fully anomalous video (not mixed)
        s = rng.random(T)
        if ties:
            s = np.round(s, 1)
        s = s + 0.3 * gt * rng.random()
        vids.append(Video(f"v{i}", s, gt, fps=10))
    return vids


def brute(videos):
    U_in = P_in = U_cr = P_cr = 0.0
    for i, a in enumerate(videos):
        for j, b in enumerate(videos):
            sp = a.scores[a.gt == 1][:, None]; sn = b.scores[b.gt == 0][None, :]
            u = (sp > sn).sum() + 0.5 * (sp == sn).sum(); p = sp.size * sn.size
            if i == j:
                U_in += u; P_in += p
            else:
                U_cr += u; P_cr += p
    return U_in / P_in, U_cr / P_cr, P_in / (P_in + P_cr), (U_in + U_cr) / (P_in + P_cr)


@pytest.mark.parametrize("seed", range(5))
def test_auroc_ap_match_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 500); s = np.round(rng.random(500), 2) + 0.2 * y
    w = rng.integers(1, 5, 500)
    assert weighted_auroc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert weighted_ap(s, y) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert weighted_auroc(s, y, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-12)
    assert weighted_ap(s, y, w) == pytest.approx(average_precision_score(y, s, sample_weight=w), abs=1e-12)


def test_rle_exact():
    s = np.repeat([0.1, 0.5, 0.5, 0.9], 16); y = np.repeat([0, 0, 1, 1], 16)
    cs, cy, cw = rle(s, y)
    assert cw.sum() == s.size and len(cs) == 4
    assert weighted_auroc(cs, cy, cw) == pytest.approx(roc_auc_score(y, s))


@pytest.mark.parametrize("seed", range(4))
def test_decomposition_vs_bruteforce(seed):
    vids = rand_videos(seed)
    within, cross, w, micro = brute(vids)
    d = decompose_auroc(vids)
    assert d["within_auroc"] == pytest.approx(within, abs=1e-12)
    assert d["cross_auroc"] == pytest.approx(cross, abs=1e-12)
    assert d["w"] == pytest.approx(w, abs=1e-12)
    assert d["micro_auroc"] == pytest.approx(micro, abs=1e-12)
    s = np.concatenate([v.scores for v in vids]); y = np.concatenate([v.gt for v in vids])
    assert d["micro_auroc"] == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert abs(d["w"] * d["within_auroc"] + (1 - d["w"]) * d["cross_auroc"] - d["micro_auroc"]) < 1e-9


def test_perfect_constant_reversed():
    vids = rand_videos(1, ties=False)
    perfect = [Video(v.name, v.gt.astype(float) + 0.01 * np.arange(v.gt.size) / v.gt.size, v.gt) for v in vids]
    m = frame_metrics(perfect)
    assert m["micro_auroc"] == 1.0 and m["within_auroc"] == 1.0 and m["macro_auroc"] == 1.0
    assert m["micro_ap"] == pytest.approx(1.0)
    rev = [Video(v.name, -v.scores, v.gt) for v in perfect]
    assert frame_metrics(rev)["within_auroc"] == 0.0
    const = [Video(v.name, np.full(v.gt.size, v.gt.mean()), v.gt) for v in vids]
    mc = frame_metrics(const)
    assert mc["within_auroc"] == 0.5 and mc["macro_auroc"] == 0.5
    assert mc["micro_auroc"] == pytest.approx(video_constant_oracle(vids)["oracle_const_micro_auroc"])
    # retention of a video-constant score is exactly 1
    assert video_mean_retention(const, mc)["r_mean_auroc"] == pytest.approx(1.0)
    # shuffling a video-constant score changes nothing
    sh = shuffle_test(const, n_perm=2, base=mc)
    assert sh["shuf_drop_micro_auroc"] == pytest.approx(0.0, abs=1e-12)


def test_oracle_is_upper_bound_for_constant_scores():
    vids = rand_videos(3)
    best = video_constant_oracle(vids)["oracle_const_micro_auroc"]
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = rng.random(len(vids))
        m = decompose_auroc([Video(v.name, np.full(v.gt.size, c[i]), v.gt) for i, v in enumerate(vids)])
        assert m["micro_auroc"] <= best + 1e-12


def test_all_ties():
    vids = rand_videos(2)
    flat = [Video(v.name, np.zeros(v.gt.size), v.gt) for v in vids]
    m = frame_metrics(flat)
    assert m["micro_auroc"] == 0.5 and m["within_auroc"] == 0.5 and m["cross_auroc"] == 0.5


def test_runs_tiou():
    r = runs(np.array([0, 1, 1, 0, 1, 0, 0, 1]))
    assert r.tolist() == [[1, 3], [4, 5], [7, 8]]
    assert tiou(np.array([[0, 10]]), np.array([[5, 15], [20, 30]])).tolist()[0] == pytest.approx([5 / 15, 0])


def test_event_map_perfect_and_bad():
    T = 200
    vids = []
    for i in range(6):
        gt = np.zeros(T, int)
        if i % 2:
            gt[50 + i * 5: 100 + i * 5] = 1
        vids.append(Video(f"v{i}", gt.astype(float), gt, fps=10))
    m = event_map(vids)
    assert m["event_map_avg"] == pytest.approx(1.0)
    shifted = [Video(v.name, np.roll(v.gt, 100).astype(float), v.gt) for v in vids]
    assert event_map(shifted)["event_map_avg"] == pytest.approx(0.0)
    f = f1_at_threshold(vids, 0.5)
    assert f["f1@0.5"] == pytest.approx(1.0)


def test_operating_points_perfect():
    vids = rand_videos(4, ties=False)
    perfect = [Video(v.name, v.gt.astype(float), v.gt, fps=10) for v in vids]
    op = operating_points(perfect)
    assert op["frame_recall@fpr0.001"] == 1.0
    assert op["event_recall@fpr0.01"] == 1.0
    assert op["false_alarms_per_hour@recall0.9"] == 0.0
    assert op["latency_median_s@fpr0.01"] == 0.0


def test_bootstrap_identity_and_paired():
    vids = rand_videos(5)
    c = BootCache(vids)
    st = c.stats(np.ones(len(vids)))
    m = frame_metrics(vids)
    for k in ("micro_auroc", "micro_ap", "within_auroc", "macro_auroc"):
        assert st[k] == pytest.approx(m[k], abs=1e-10), k
    assert st["event_map_avg"] == pytest.approx(event_map(vids)["event_map_avg"], abs=1e-10)
    # duplicated-video weighting equals explicit duplication
    cnt = np.zeros(len(vids)); cnt[[1, 2, 2, 4, 5, 7]] = [1, 2, 0, 1, 3, 1]
    cnt = np.array([0, 1, 2, 0, 1, 3, 0, 1, 0, 0, 0, 0], float)
    dup = []
    for i, v in enumerate(vids):
        for r in range(int(cnt[i])):
            dup.append(Video(f"{v.name}_{r}", v.scores, v.gt))
    md = frame_metrics(dup)
    sd = c.stats(cnt)
    for k in ("micro_auroc", "micro_ap", "within_auroc"):
        assert sd[k] == pytest.approx(md[k], abs=1e-10), k
    pb = paired_bootstrap(c, c, n_boot=50)
    assert pb["micro_auroc"]["delta"] == 0.0


def test_upsample():
    u = upsample(np.array([1, 2, 3]), 40, 16)
    assert u.size == 40 and u[0] == 1 and u[16] == 2 and u[39] == 3
    u2 = upsample(np.array([1, 2]), 40, 16)
    assert u2[-1] == 2 and u2.size == 40


def test_evaluate_runs():
    res = evaluate(rand_videos(6), n_boot=20, theta=0.5)
    for k in ("micro_auroc", "within_auroc", "r_mean_auroc", "shuf_drop_within_auroc",
              "event_map_avg", "frame_recall@fpr0.01", "micro_auroc_ci_lo", "f1@0.3"):
        assert k in res, k


def test_event_map_monotone_invariant():
    vids = rand_videos(7, ties=False)
    a = event_map(vids)["event_map_avg"]
    tr = [Video(v.name, np.exp(3 * v.scores) ** 0.3 + 5, v.gt) for v in vids]
    assert event_map(tr)["event_map_avg"] == pytest.approx(a, abs=1e-12)


def test_whole_video_event_map():
    from vadlf.eval import whole_video_event_map
    T = 100
    vids = [Video("a", np.full(T, 0.9), np.ones(T, int)), Video("b", np.full(T, 0.1), np.zeros(T, int))]
    assert whole_video_event_map(vids)["wholevideo_event_map_avg"] == pytest.approx(1.0)


def test_wdr_video_constant_is_zero_and_invariant():
    import numpy as np
    from vadlf.eval import wdr
    rng = np.random.default_rng(0)
    labels = {f"v{i}": int(i % 2) for i in range(20)}
    const = {k: np.full(30, float(rng.random()) + lab) for k, lab in labels.items()}
    assert wdr(const, labels)["wdr"] < 1e-12
    noisy = {k: rng.random(30) for k in labels}
    r1 = wdr(noisy, labels)["wdr"]
    r2 = wdr({k: np.exp(3 * v) for k, v in noisy.items()}, labels)["wdr"]   # monotone transform
    assert 0.5 < r1 <= 1.0 and abs(r1 - r2) < 1e-12


def test_cli_roundtrip(tmp_path):
    import numpy as np
    from vadlf.eval.io import save_scores, save_gt
    from vadlf.eval.cli import main
    rng = np.random.default_rng(1)
    gts = {f"v{i}": (np.arange(160) // 16 % 5 == (i % 5)).astype(np.uint8) * (i % 2) for i in range(12)}
    save_gt(tmp_path / "gt.npz", gts, fps=30.0, order=sorted(gts))
    save_scores(tmp_path / "runs" / "scores_a.npz", {k: rng.random(10) for k in gts})
    assert main(["--scores", str(tmp_path / "runs"), "--gt", str(tmp_path / "gt.npz"), "--n-boot", "0",
                 "--out", str(tmp_path / "lb")]) == 0
    assert (tmp_path / "lb.csv").exists() and (tmp_path / "runs" / "metrics_a.json").exists()
