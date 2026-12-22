"""
Shared modelling and evaluation helpers (Stage 4 onwards).

Why a module: Model A (RFM, Stage 4) and Model C (RFM + NMF, Stage 6) must be
scored with exactly the same code, splits and seeds, otherwise the A vs C
comparison would not be fair.

Conventions (decided 2026-11-27):
  - Main metric ROC-AUC (tuning on val + choosing the winner); PR-AUC co-main.
  - Threshold-based metrics use a fixed threshold of 0.5.
  - Final models are trained on the train split only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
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
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():  # only one class -> AUC undefined
            continue
        stats.append(metric(y[idx], p[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return lo, hi


def metrics_by_snapshot(df, p, threshold=0.5, n_boot=1000, seed=SEED):
    """One metrics row per SnapshotDate in df, plus a 'pooled' row.

    df must contain SnapshotDate and TARGET; p is aligned with df's rows.
    ROC-AUC and PR-AUC get bootstrap 95% CIs. For the pooled row the bootstrap
    is stratified by snapshot (resampling inside each snapshot), because the
    same customer can appear in several snapshots.
    """
    p = np.asarray(p)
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
    r.update(_stratified_bootstrap(df, p, n_boot, seed))
    rows.append(r)
    return pd.DataFrame(rows)


def paired_bootstrap_delta(df, p_a, p_b, metric, n_boot=1000, seed=SEED, alpha=0.05):
    """Paired bootstrap of delta = metric(y, p_b) - metric(y, p_a) on the SAME rows.

    Used for the A vs C comparison (Stage 6). In every replicate the same
    resampled rows are scored with both models, so row-level noise that hits
    both models cancels out. That makes it much more sensitive than comparing
    two separate confidence intervals.

    Returns one row per SnapshotDate (resampling the customers of that
    snapshot) plus a 'pooled' row (resampling within each snapshot, because a
    customer can appear in several snapshots), with columns:
      delta, delta_lo, delta_hi (percentile CI), p_value (two-sided).
    The p-value is 2 * min(share of replicates with delta <= 0, share >= 0),
    with a +1 correction so it is never exactly 0 (smallest ~ 2/(n_boot+1)).
    For ROC-AUC / PR-AUC a positive delta means b is better; for Brier
    (lower = better) a negative delta means b is better.
    """
    y = df[TARGET].values
    p_a, p_b = np.asarray(p_a), np.asarray(p_b)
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
        return {"SnapshotDate": label, "delta": point, "delta_lo": lo, "delta_hi": hi,
                "p_value": min(1.0, 2 * min(p_le, p_ge))}

    rows = []
    for snap, g in groups.items():
        rows.append(summarise(str(pd.Timestamp(snap).date()), g,
                              lambda g=g: g[rng.integers(0, len(g), len(g))]))
    all_idx = np.concatenate(list(groups.values()))
    glist = list(groups.values())
    rows.append(summarise("pooled", all_idx,
                          lambda: np.concatenate([g[rng.integers(0, len(g), len(g))] for g in glist])))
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


def _stratified_bootstrap(df, p, n_boot, seed, alpha=0.05):
    """Pooled ROC-AUC / PR-AUC CI, resampling within each snapshot."""
    rng = np.random.default_rng(seed)
    y = df[TARGET].values
    groups = list(df.groupby("SnapshotDate").indices.values())
    aucs, aps = [], []
    for _ in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        aucs.append(roc_auc_score(y[idx], p[idx]))
        aps.append(average_precision_score(y[idx], p[idx]))
    q = [alpha / 2, 1 - alpha / 2]
    (a_lo, a_hi), (p_lo, p_hi) = np.quantile(aucs, q), np.quantile(aps, q)
    return {"roc_auc_lo": a_lo, "roc_auc_hi": a_hi, "pr_auc_lo": p_lo, "pr_auc_hi": p_hi}
