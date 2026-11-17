"""Statistics for the report: subject-level bootstrap CIs, tests against chance, SEG vs SUBJ tests, Holm.

Why the bootstrap resamples SUBJECTS and not segments: segments of the same person are correlated, so a
segment bootstrap gives intervals that are too narrow. Each bootstrap sample draws subjects with
replacement and keeps all their segments (cluster bootstrap).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

B_DEFAULT = 2000


def _cluster_index(groups):
    codes, uniq = pd.factorize(np.asarray(groups))
    members = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    return members


def bootstrap_auc(y, p, groups, B=B_DEFAULT, seed=0, level="segment"):
    """Subject-level bootstrap of the AUC.

    level="segment": AUC over the segments of the resampled subjects.
    level="subject": AUC over per-subject mean scores (only meaningful if y is constant within subject).
    Returns dict(auc, lo, hi, boot) with a 95% percentile interval; resamples with one class are skipped.
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    members = _cluster_index(groups)
    if level == "subject":
        y = np.array([y[m][0] for m in members])
        p = np.array([p[m].mean() for m in members])
        members = [np.array([k]) for k in range(len(members))]
    point = roc_auc_score(y, p)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(B):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[idx])) < 2:
            continue
        boot.append(roc_auc_score(y[idx], p[idx]))
    boot = np.asarray(boot)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"auc": point, "lo": lo, "hi": hi, "boot": boot}


def p_above(auc, boot, null=0.5):
    """One-sided p-value for 'AUC > null', Wald test with the subject-bootstrap standard error.

    A percentile p (share of bootstrap AUCs <= null) cannot go below 1/(B+1), which Holm over ~100 tests
    would push above 0.05 even for AUC 0.99; the Wald form uses the same clustered SE without that floor.
    """
    se = float(np.std(boot, ddof=1))
    if not se > 0:
        return 0.0 if auc > null else 1.0
    return float(stats.norm.sf((auc - null) / se))


def bootstrap_auc_diff(y, p_a, p_b, groups, B=B_DEFAULT, seed=0):
    """Paired subject-level bootstrap of AUC(a) - AUC(b) on the SAME rows (e.g. before vs after mitigation).

    Returns dict(diff, lo, hi, p_two_sided).
    """
    y, p_a, p_b = np.asarray(y).astype(int), np.asarray(p_a, float), np.asarray(p_b, float)
    members = _cluster_index(groups)
    point = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[idx])) < 2:
            continue
        d.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    d = np.asarray(d)
    lo, hi = np.quantile(d, [0.025, 0.975])
    p = min(1.0, 2 * min((1 + np.sum(d <= 0)) / (1 + len(d)), (1 + np.sum(d >= 0)) / (1 + len(d))))
    return {"diff": point, "lo": lo, "hi": hi, "p_two_sided": p}


def compare_folds(a, b, paired=False, alternative="greater"):
    """SEG vs SUBJ on per-fold scores.

    paired=False (default): the SEG and SUBJ folds are DIFFERENT partitions, so fold i of one is not
    paired with fold i of the other -> exact Mann-Whitney U. With 5 vs 5 folds the smallest one-sided
    p is 1/252 = 0.004.
    paired=True: Wilcoxon signed-rank, for scores that really are paired (same test subjects / same seed).
    With n pairs the smallest one-sided p is 1/2^n (0.031 for n = 5).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if paired:
        r = stats.wilcoxon(a, b, alternative=alternative, method="exact")
        test = "wilcoxon_signed_rank"
    else:
        r = stats.mannwhitneyu(a, b, alternative=alternative, method="exact")
        test = "mann_whitney_u"
    return {"test": test, "statistic": float(r.statistic), "p": float(r.pvalue),
            "mean_a": a.mean(), "sd_a": a.std(ddof=1), "mean_b": b.mean(), "sd_b": b.std(ddof=1),
            "diff": a.mean() - b.mean()}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input). NaN stays NaN."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out
