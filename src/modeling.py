"""
Shared model builders, grids and tuning loop (Stage 4 onwards).

Moved from notebooks/04_rfm_baseline.ipynb so that Stage 6 trains Model A, B
and C with exactly the same models, grids, seeds and selection rule. The only
change: tune() keeps just the best fitted model instead of all of them, to save
memory when it is called hundreds of times (the selection rule is unchanged).
Notebook 04 keeps its own copy (it is the historical record of Stage 4);
notebook 06 checks that this module reproduces the Stage 4 predictions exactly.
"""

from itertools import product

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import SEED, TARGET, LOG_FEATURES, add_log_features, classification_metrics


def make_xy(df, features, log_cols=None):
    """Feature matrix X (log1p on skewed columns) and target y.

    By default log1p is applied to the columns of `features` that are in
    LOG_FEATURES (Stage 4 rule). `log_cols` adds further columns to log
    (used for raw NMF W in the Stage 6 sensitivity check).
    """
    to_log = [c for c in features if c in LOG_FEATURES] + list(log_cols or [])
    X = add_log_features(df, to_log)[features]
    return X, df[TARGET].values


def build_lr(C):
    return Pipeline([("scaler", StandardScaler()),
                     ("lr", LogisticRegression(C=C, max_iter=1000, random_state=SEED))])


def build_rf(max_depth, min_samples_leaf):
    return RandomForestClassifier(n_estimators=300, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf,
                                  n_jobs=-1, random_state=SEED)


def build_hgb(learning_rate, max_depth, max_iter):
    return HistGradientBoostingClassifier(learning_rate=learning_rate, max_depth=max_depth,
                                          max_iter=max_iter, min_samples_leaf=50,
                                          early_stopping=False, random_state=SEED)


LR_GRID = {"C": [0.01, 0.1, 1, 10]}
RF_GRID = {"max_depth": [4, 6, 8, None], "min_samples_leaf": [20, 50, 100]}
HGB_GRID = {"learning_rate": [0.03, 0.1], "max_depth": [2, 3, None], "max_iter": [100, 300]}

FAMILIES = [("LogReg", build_lr, LR_GRID),
            ("RandomForest", build_rf, RF_GRID),
            ("HistGB", build_hgb, HGB_GRID)]


def tune(name, build, grid, X_tr, y_tr, X_va, y_va, verbose=True):
    """Fit every grid combination on train, score on val; best = highest val ROC-AUC.

    Returns (table of all val metrics, best fitted model). No random-fold CV:
    a single later validation period keeps the chronological order.
    """
    keys = list(grid)
    rows = []
    best_auc, best_model = -1.0, None
    for values in product(*grid.values()):
        params = dict(zip(keys, values))
        model = build(**params).fit(X_tr, y_tr)
        p = model.predict_proba(X_va)[:, 1]
        m = classification_metrics(y_va, p)
        rows.append({"model": name, "params": str(params), **m})
        if m["roc_auc"] > best_auc:  # strict '>' = first best wins, same as idxmax
            best_auc, best_model = m["roc_auc"], model
    table = pd.DataFrame(rows)
    if verbose:
        best = int(table["roc_auc"].idxmax())
        print(f"{name}: best val ROC-AUC {table.loc[best, 'roc_auc']:.4f} with {table.loc[best, 'params']}")
    return table, best_model
