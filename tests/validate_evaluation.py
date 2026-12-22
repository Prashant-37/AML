"""Validation checks for the statistical inference in src/evaluation.py.

Run from the project root (takes about 1 minute):
    .venv\\Scripts\\python.exe tests\\validate_evaluation.py

What is checked:
  1. The customer-level (cluster) bootstrap sampler keeps customers whole and
     respects sampling multiplicity; with one row per customer it is a row bootstrap.
  2. Reproducibility: recomputing the metrics and the paired A vs C comparison
     from the saved test predictions gives exactly the saved result CSVs
     (point estimates, per-snapshot CIs and pooled cluster-bootstrap CIs).
  3. The cluster-robust Wald test reduces to the Pearson chi-square when every
     customer has a single row.
  4. Simulation with correlated customer rows (null hypothesis true): the cluster
     methods keep their nominal level, the row-level methods do not.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score

project_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_dir))
from src.evaluation import (load_splits, metrics_by_snapshot, paired_bootstrap_delta,  # noqa: E402
                            make_cluster_sampler, cluster_wald_equal_means)

RES = project_dir / "results"


def read_csv(name):
    return pd.read_csv(RES / name, float_precision="round_trip")


# 1. Cluster sampler -----------------------------------------------------------
rng = np.random.default_rng(0)
cl = np.array([1, 1, 1, 2, 3, 3, 4, 4, 4, 4])
full = pd.Series(cl).value_counts()
draw = make_cluster_sampler(cl, rng)
for _ in range(200):
    vc = pd.Series(cl[draw()]).value_counts()
    assert all(vc[c] % full[c] == 0 for c in vc.index)          # whole customers only
    assert sum(vc[c] // full[c] for c in vc.index) == len(full)  # exactly G customers drawn
single = make_cluster_sampler(np.arange(50), rng)
assert all(len(single()) == 50 for _ in range(50))               # singletons -> row bootstrap
print("1. Cluster sampler: customers kept whole, multiplicity respected.")

# 2. Reproduce saved results from saved predictions ----------------------------
_, _, test = load_splits(project_dir)
p4 = pd.read_parquet(RES / "stage4_test_predictions.parquet")
p6 = pd.read_parquet(RES / "stage6_test_predictions.parquet")
assert (p4["Customer ID"].values == test["Customer ID"].values).all()
assert (p6["Customer ID"].values == test["Customer ID"].values).all()

saved = read_csv("stage4_test_metrics.csv")
saved = saved[(saved.feature_set == "RFM") & (saved.model == "LogReg")].reset_index(drop=True)
new = metrics_by_snapshot(test, p4["p_RFM_LogReg"].values)
num = [c for c in saved.columns if c not in ("SnapshotDate", "feature_set", "model")]
assert np.allclose(new[num].values.astype(float), saved[num].values.astype(float), rtol=0, atol=1e-12)
print("2a. Model A (LogReg) metrics and CIs reproduced from saved predictions.")

saved_p = read_csv("stage6_paired_comparison.csv")
saved_p = saved_p[(saved_p.comparison == "C vs A") & (saved_p.family == "LogReg")
                  & (saved_p.metric == "roc_auc")].reset_index(drop=True)
new_p = paired_bootstrap_delta(test, p6["p_A_LogReg"], p6["p_C_LogReg"], roc_auc_score)
cols = ["delta", "delta_lo", "delta_hi", "p_value", "delta_se", "p_value_wald"]
assert np.allclose(new_p[cols].values, saved_p[cols].values, rtol=0, atol=1e-12)
print("2b. Paired C vs A (LogReg, ROC-AUC) reproduced from saved predictions:")
print(new_p[["SnapshotDate"] + cols].round(4).to_string(index=False))

# 3. Wald test with one row per customer ~ Pearson chi-square ------------------
rng = np.random.default_rng(1)
g = rng.integers(0, 5, 4000)
y = (rng.random(4000) < 0.4 + 0.03 * g).astype(int)
w = cluster_wald_equal_means(y, g, np.arange(4000))
chi = chi2_contingency(pd.crosstab(g, y), correction=False)[0]
assert abs(w["W"] / chi - 1) < 0.1
assert np.allclose(w["se"], np.sqrt(w["means"] * (1 - w["means"]) / np.bincount(g)), rtol=0.01)
print(f"3. Singleton clusters: Wald W = {w['W']:.2f} vs Pearson chi2 = {chi:.2f}.")


# 4. Simulation: correlated customers, null hypothesis true --------------------
def simulate(seed, n_cust=600, T=4, effect_sd=1.5):
    r = np.random.default_rng(seed)
    u = r.normal(0, effect_sd, n_cust)                     # customer effect -> correlated rows
    cust = np.repeat(np.arange(n_cust), T)
    grp = np.where(r.random(n_cust) < 0.5, 0, 1)[cust]     # group mostly stable per customer
    flip = r.random(len(cust)) < 0.2
    grp[flip] = r.integers(0, 4, flip.sum())               # 4 groups, no group effect (null)
    y = (r.random(len(cust)) < 1 / (1 + np.exp(-u[cust]))).astype(int)
    return y, grp, cust                                    # true mean 0.5 by symmetry


R, B = 300, 300
rej_naive = rej_wald = cov_row = cov_cl = 0
t0 = time.time()
for s in range(R):
    y, grp, cust = simulate(s)
    rej_naive += chi2_contingency(pd.crosstab(grp, y))[1] < 0.05
    rej_wald += cluster_wald_equal_means(y, grp, cust)["p_value"] < 0.05
    rr = np.random.default_rng(s)
    row_means = [y[rr.integers(0, len(y), len(y))].mean() for _ in range(B)]
    d = make_cluster_sampler(cust, rr)
    cl_means = [y[d()].mean() for _ in range(B)]
    lo, hi = np.quantile(row_means, [0.025, 0.975]); cov_row += lo <= 0.5 <= hi
    lo, hi = np.quantile(cl_means, [0.025, 0.975]); cov_cl += lo <= 0.5 <= hi
print(f"4. Simulation ({R} datasets, {time.time() - t0:.0f}s):")
print(f"   rejection rate of a true null at 5%: naive chi2 {rej_naive / R:.3f}, cluster Wald {rej_wald / R:.3f}")
print(f"   95% CI coverage of the mean: row bootstrap {cov_row / R:.3f}, cluster bootstrap {cov_cl / R:.3f}")
assert 0.92 <= cov_cl / R <= 0.98 and rej_wald / R <= 0.08
assert cov_row / R < cov_cl / R and rej_naive / R > rej_wald / R
print("All validation checks passed.")
