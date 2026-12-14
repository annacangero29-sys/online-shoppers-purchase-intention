"""Shared evaluation code for all three models (Elif).

Same metrics, same folds and the same threshold rule for every model.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from .pipeline import make_pipeline


def get_scores(model, X):
    """Purchase scores and the model's default threshold.

    Logistic regression and random forest give probabilities (default threshold 0.5);
    the SVM gives decision values (default threshold 0).
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], 0.5
    return model.decision_function(X), 0.0


def compute_metrics(y_true, scores, threshold):
    """F1, precision and recall at a threshold; ROC-AUC and PR-AUC are threshold-free."""
    y_pred = (scores >= threshold).astype(int)
    return {"f1": f1_score(y_true, y_pred, zero_division=0),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, scores),
            "pr_auc": average_precision_score(y_true, scores)}


def cross_validate_model(model, X, y, folds, drop=()):
    """Fit a fresh pipeline on each training fold and score its validation fold.

    Returns the per-fold metrics at the default threshold and the out-of-fold
    scores (one score per training row, from the model that did not see it).
    """
    rows = []
    oof = np.full(len(y), np.nan)
    for k, fold in enumerate(folds):
        pipe = make_pipeline(clone(model), drop)
        pipe.fit(X.iloc[fold["train"]], y[fold["train"]])
        scores, default_thr = get_scores(pipe, X.iloc[fold["val"]])
        oof[fold["val"]] = scores
        m = compute_metrics(y[fold["val"]], scores, default_thr)
        m["fold"] = k + 1
        rows.append(m)
    return pd.DataFrame(rows).set_index("fold"), oof


def best_threshold(y_true, scores):
    """Threshold that maximizes F1. Use it on out-of-fold scores, never on test scores."""
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 197)))
    f1s = np.array([f1_score(y_true, (scores >= t).astype(int)) for t in grid])
    i = int(np.argmax(f1s))
    return grid[i], f1s[i], grid, f1s


def metrics_per_fold(y, oof, folds, threshold):
    """Per-fold metrics of the out-of-fold scores at a given threshold.

    At a threshold tuned on these same scores, F1 is slightly optimistic.
    """
    rows = [compute_metrics(y[f["val"]], oof[f["val"]], threshold) for f in folds]
    return pd.DataFrame(rows, index=range(1, len(folds) + 1))


def summarize(per_fold):
    """Mean and standard deviation over folds, for the report."""
    return per_fold.agg(["mean", "std"]).T


def bootstrap_ci(y_true, scores, threshold, n_boot=1000, seed=45, alpha=0.05):
    """Point estimate and 95% bootstrap confidence interval for every metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        stats.append(compute_metrics(y_true[idx], scores[idx], threshold))
    boot = pd.DataFrame(stats)
    point = pd.Series(compute_metrics(y_true, scores, threshold))
    return pd.DataFrame({"estimate": point,
                         "ci_low": boot.quantile(alpha / 2),
                         "ci_high": boot.quantile(1 - alpha / 2)})
