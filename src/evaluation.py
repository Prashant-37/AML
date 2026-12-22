"""
Shared modelling and evaluation helpers (Stage 4 onwards).

Why a module: Model A (RFM, Stage 4) and Model C (RFM + NMF, Stage 6) must be
scored with exactly the same code, splits and seeds, otherwise the A vs C
comparison would not be fair.

Conventions (decided 2026-11-27):
  - Main metric ROC-AUC (tuning on val + choosing the winner); PR-AUC co-main.
  - Threshold-based metrics use a fixed threshold of 0.5.
  - Final models are trained on the train split only.

Uncertainty (corrected 2026-12-22):
  - Within ONE snapshot every customer appears once, so rows are independent
    customers and the bootstrap resamples rows.
  - POOLED over several snapshots, the same customer appears up to 4 times (test:
    10,914 rows from 3,265 customers). Those rows are correlated, so the pooled
    bootstrap resamples CUSTOMERS (a cluster bootstrap): a drawn customer brings
    all of their rows, and a customer drawn twice brings them twice.
  - Paired comparisons use the same resampled rows for both models.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SEED = 42
TARGET = "Repurchased90Days"
CLUSTER = "Customer ID"   # sampling unit of the pooled (cluster) bootstrap
RFM_FEATURES = ["Recency", "Frequency", "Monetary"]  # Model A, exactly these three
EXTRA_FEATURES = ["GrossMonetary", "ReturnedValue", "AvgOrderValue",
                  "UniqueProducts", "TenureDays"]     # separate experiments only
# Right-skewed count / money columns that get log1p before modelling
LOG_FEATURES = ["Frequency", "Monetary", "GrossMonetary", "ReturnedValue",
                "AvgOrderValue", "UniqueProducts"]


def load_splits(project_dir):
    """Load snapshot_features.parquet and return (train, val, test).

    Rows with Split == "purged" are dropped: their 90-day label windows overlap
    the next split, so they must never be modelled.
    """
    df = pd.read_parquet(Path(project_dir) / "data" / "snapshot_features.parquet")
    df = df[df["Split"] != "purged"].reset_index(drop=True)
    train = df[df["Split"] == "train"].reset_index(drop=True)
    val = df[df["Split"] == "val"].reset_index(drop=True)
    test = df[df["Split"] == "test"].reset_index(drop=True)
    return train, val, test


def add_log_features(df, cols):
    """Return a copy of df where each column in cols is replaced by log1p(col).

    log1p is a fixed formula (nothing is learned from the data), so applying it
    to every split does not leak information. All these columns are >= 0.
    """
    out = df.copy()
    for c in cols:
        assert (out[c] >= 0).all(), f"{c} has negative values"
        out[c] = np.log1p(out[c])
    return out


def classification_metrics(y, p, threshold=0.5):
    """All Stage 4 metrics for true labels y and predicted probabilities p."""
    y = np.asarray(y)
    p = np.asarray(p)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "pos_rate": y.mean(),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def bootstrap_ci(y, p, metric, n=1000, seed=SEED, alpha=0.05):
    """Percentile bootstrap confidence interval of metric(y, p).

    Resamples rows with replacement. Use it within one snapshot, where every
    customer appears once, so rows are independent customers.
    """
    y = np.asarray(y)
    p = np.asarray(p)
    rng = np.random.default_rng(seed)
    stats_ = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():  # only one class -> AUC undefined
            continue
        stats_.append(metric(y[idx], p[idx]))
    lo, hi = np.quantile(stats_, [alpha / 2, 1 - alpha / 2])
    return lo, hi


def make_cluster_sampler(clusters, rng):
    """Return a function that draws one customer-level (cluster) bootstrap sample.

    clusters: one cluster label per row (here the Customer ID).
    Each call draws G customers with replacement out of the G distinct customers
    and returns the row indices of every drawn customer. A customer drawn twice
    contributes all of their rows twice (sampling multiplicity is respected), so
    the number of rows varies a little between replicates.
    """
    codes, uniques = pd.factorize(np.asarray(clusters))
    n_clusters = len(uniques)
    rows = np.arange(len(codes))

    def draw():
        counts = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
        return np.repeat(rows, counts[codes])

    return draw


def _check_one_row_per_customer(df, cluster_col):
    """Per-snapshot bootstraps resample rows: valid only if each customer appears once."""
    dup = df.duplicated(["SnapshotDate", cluster_col]).any()
    assert not dup, "a customer appears twice in one snapshot: row bootstrap invalid"


def metrics_by_snapshot(df, p, threshold=0.5, n_boot=1000, seed=SEED, cluster_col=CLUSTER):
    """One metrics row per SnapshotDate in df, plus a 'pooled' row.

    df must contain SnapshotDate, TARGET and cluster_col; p is aligned with df's rows.
    ROC-AUC and PR-AUC get bootstrap 95% CIs:
      - per snapshot: rows (= distinct customers) are resampled;
      - pooled: customers are resampled (cluster bootstrap), because the same
        customer appears in several snapshots and their rows are correlated.
    Point estimates do not depend on the bootstrap.
    """
    p = np.asarray(p)
    _check_one_row_per_customer(df, cluster_col)
    rows = []
    for snap, idx in df.groupby("SnapshotDate").indices.items():
        y_s, p_s = df[TARGET].values[idx], p[idx]
        r = {"SnapshotDate": str(pd.Timestamp(snap).date()),
             **classification_metrics(y_s, p_s, threshold)}
        r["roc_auc_lo"], r["roc_auc_hi"] = bootstrap_ci(y_s, p_s, roc_auc_score, n_boot, seed)
        r["pr_auc_lo"], r["pr_auc_hi"] = bootstrap_ci(y_s, p_s, average_precision_score, n_boot, seed)
        rows.append(r)

    y_all = df[TARGET].values
    r = {"SnapshotDate": "pooled", **classification_metrics(y_all, p, threshold)}
    r.update(_cluster_bootstrap(df, p, n_boot, seed, cluster_col))
    rows.append(r)
    return pd.DataFrame(rows)


def paired_bootstrap_delta(df, p_a, p_b, metric, n_boot=1000, seed=SEED, alpha=0.05,
                           cluster_col=CLUSTER):
    """Paired bootstrap of delta = metric(y, p_b) - metric(y, p_a) on the SAME rows.

    Used for the A vs C comparison (Stage 6). In every replicate the same
    resampled rows are scored with both models, so row-level noise that hits
    both models cancels out. That makes it much more sensitive than comparing
    two separate confidence intervals.

    Returns one row per SnapshotDate (resampling the customers of that snapshot,
    one row each) plus a 'pooled' row (cluster bootstrap: resampling customers,
    each bringing all of their snapshot rows), with columns:
      delta      point estimate on the original rows;
      delta_lo, delta_hi   percentile 95% CI;
      delta_se   bootstrap standard error (sd of the replicate deltas);
      p_value    two-sided bootstrap p-value (main one, see below);
      p_value_wald   two-sided normal-approximation p-value, 2*(1 - Phi(|delta|/se)),
                 reported only as a robustness check.

    p_value inverts the percentile interval: it is the smallest alpha for which
    the (1 - alpha) percentile CI excludes 0, i.e.
        2 * min(share of replicates with delta <= 0, share with delta >= 0),
    with a +1 correction in numerator and denominator so it is never exactly 0
    (smallest possible value 2 / (n_boot + 1), about 0.002 for 1,000 replicates).
    It is therefore consistent with the reported CI (p < alpha roughly when the CI
    excludes 0) and needs no normality assumption. It assumes the bootstrap
    distribution of delta is roughly symmetric around the estimate, which the
    Wald column lets us check.
    For ROC-AUC / PR-AUC a positive delta means b is better; for Brier
    (lower = better) a negative delta means b is better.
    """
    y = df[TARGET].values
    p_a, p_b = np.asarray(p_a), np.asarray(p_b)
    _check_one_row_per_customer(df, cluster_col)
    groups = df.groupby("SnapshotDate").indices
    rng = np.random.default_rng(seed)

    def summarise(label, idx_list, sampler):
        point = metric(y[idx_list], p_b[idx_list]) - metric(y[idx_list], p_a[idx_list])
        deltas = []
        for _ in range(n_boot):
            idx = sampler()
            if y[idx].min() == y[idx].max():
                continue
            deltas.append(metric(y[idx], p_b[idx]) - metric(y[idx], p_a[idx]))
        deltas = np.asarray(deltas)
        lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
        m = len(deltas)
        p_le = ((deltas <= 0).sum() + 1) / (m + 1)
        p_ge = ((deltas >= 0).sum() + 1) / (m + 1)
        se = deltas.std(ddof=1)
        return {"SnapshotDate": label, "delta": point, "delta_lo": lo, "delta_hi": hi,
                "p_value": min(1.0, 2 * min(p_le, p_ge)), "delta_se": se,
                "p_value_wald": 2 * stats.norm.sf(abs(point) / se) if se > 0 else np.nan}

    rows = []
    for snap, g in groups.items():
        rows.append(summarise(str(pd.Timestamp(snap).date()), g,
                              lambda g=g: g[rng.integers(0, len(g), len(g))]))
    # Pooled: all rows, customer-level cluster bootstrap (same rows for both models)
    all_idx = np.arange(len(df))
    rows.append(summarise("pooled", all_idx, make_cluster_sampler(df[cluster_col].values, rng)))
    return pd.DataFrame(rows)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate).

    Sort p ascending; the i-th smallest (0-based) is multiplied by (m - i);
    then a running maximum keeps the adjusted values monotone; capped at 1.
    """
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cluster_wald_equal_means(values, groups, clusters):
    """Cluster-robust Wald test that the mean of `values` is the same in every group.

    Used for RQ3 (values = 0/1 repurchase -> group repurchase rates; or
    values = observed - predicted -> RFM-adjusted gaps). Rows of the same
    customer (cluster) may be correlated, so a chi-square test that treats rows
    as independent is too optimistic.

    Method: regress values on one dummy per group (no intercept), so the
    coefficients are the group means. Their covariance is the cluster-robust
    "sandwich" estimate with the usual small-sample factor (CR1):
        V = G/(G-1) * (n-1)/(n-K) * B M B,  B = diag(1/n_k),  M = sum_c s_c s_c',
    where s_c[k] = sum of residuals of cluster c in group k. H0: all K means are
    equal, tested with the K-1 contrasts (mean_k - mean_1). The Wald statistic
    W is compared with F(K-1, G-1) after dividing by K-1 (conservative for
    many clusters, close to chi2(K-1)/(K-1)).

    Returns a dict with means, cluster-robust se, W, df1, df2, F, p_value.
    """
    values = np.asarray(values, dtype=float)
    g_codes, g_labels = pd.factorize(np.asarray(groups), sort=True)
    c_codes, c_labels = pd.factorize(np.asarray(clusters))
    n, K, G = len(values), len(g_labels), len(c_labels)
    n_k = np.bincount(g_codes, minlength=K).astype(float)
    means = np.bincount(g_codes, weights=values, minlength=K) / n_k
    resid = values - means[g_codes]
    S = np.zeros((G, K))
    np.add.at(S, (c_codes, g_codes), resid)        # cluster score per group
    B = np.diag(1.0 / n_k)
    V = (G / (G - 1)) * ((n - 1) / (n - K)) * B @ (S.T @ S) @ B
    R = np.hstack([-np.ones((K - 1, 1)), np.eye(K - 1)])
    d = R @ means
    W = float(d @ np.linalg.solve(R @ V @ R.T, d))
    df1, df2 = K - 1, G - 1
    F = W / df1
    return {"groups": list(g_labels), "means": means, "se": np.sqrt(np.diag(V)),
            "W": W, "df1": df1, "df2": df2, "F": F, "p_value": stats.f.sf(F, df1, df2),
            "n_rows": n, "n_clusters": G}


def _cluster_bootstrap(df, p, n_boot, seed, cluster_col=CLUSTER, alpha=0.05):
    """Pooled ROC-AUC / PR-AUC CI, resampling customers (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    y = df[TARGET].values
    draw = make_cluster_sampler(df[cluster_col].values, rng)
    aucs, aps = [], []
    for _ in range(n_boot):
        idx = draw()
        aucs.append(roc_auc_score(y[idx], p[idx]))
        aps.append(average_precision_score(y[idx], p[idx]))
    q = [alpha / 2, 1 - alpha / 2]
    (a_lo, a_hi), (p_lo, p_hi) = np.quantile(aucs, q), np.quantile(aps, q)
    return {"roc_auc_lo": a_lo, "roc_auc_hi": a_hi, "pr_auc_lo": p_lo, "pr_auc_hi": p_hi}
