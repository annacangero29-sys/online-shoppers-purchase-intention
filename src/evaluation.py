"""Shared evaluation code for all three models (Elif).

Same metrics, same folds and the same threshold rule for every model.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from .pipeline import check_columns, make_pipeline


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
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, scores),
            "pr_auc": average_precision_score(y_true, scores)}


def cross_validate_model(model, X, y, folds, drop=()):
    """Fit a fresh pipeline on each training fold and score its validation fold.

    Returns the per-fold metrics at the default threshold and the out-of-fold
    scores (one score per training row, from the model that did not see it).
    """
    check_columns(X, drop)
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
    """Threshold that maximizes F1. Use it on out-of-fold scores, never on test scores.

    Exact search over every distinct score (via precision_recall_curve), so the
    result does not depend on a grid. A row counts as positive if score >= threshold.
    Returns (threshold, F1 at it, all thresholds, F1 at each threshold).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]      # last point has no threshold
    denom = precision + recall
    f1s = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    i = int(np.argmax(f1s))
    return thresholds[i], f1s[i], thresholds, f1s


def select_config(results, simplicity, metric="pr_auc", n_folds=5):
    """Shared hyperparameter rule (decision D7), the same for all three models.

    results: one row per configuration with the per-fold validation scores in
        columns split0_test_<metric> ... split{n_folds-1}_test_<metric>, e.g.
        pd.DataFrame(GridSearchCV(..., scoring={"pr_auc": "average_precision"},
        refit=False).cv_results_).
    simplicity: list of (column, ascending) pairs, simplest first, e.g.
        LR  [("param_model__C", True), ("param_model__l1_ratio", False)]
        SVM [("param_model__C", True), ("param_model__gamma", True)]
        RF  [("param_model__min_samples_leaf", False), ("param_model__max_depth", True)]
        (max_depth=None means unlimited and is treated as infinitely deep.)

    Rule: best mean over the folds; every configuration within one standard error
    of the best (sample std of the best / sqrt(n_folds)) is a tie; among the ties
    the simplest one wins. Returns (index of the chosen row, table of all rows
    with mean, std, se and tie columns, sorted by mean).
    """
    folds = results[[f"split{k}_test_{metric}" for k in range(n_folds)]]
    table = results.copy()
    table["mean"] = folds.mean(axis=1)
    table["std"] = folds.std(axis=1)                    # sample std (ddof=1)
    best = table["mean"].idxmax()
    se = table.loc[best, "std"] / np.sqrt(n_folds)
    table["se_best"] = se
    table["tie"] = table["mean"] >= table.loc[best, "mean"] - se

    cols = [c for c, _ in simplicity]
    ascending = [a for _, a in simplicity]
    as_number = lambda col: col.map(lambda v: np.inf if v is None else v)
    ties = table[table["tie"]].sort_values(cols, ascending=ascending, key=as_number)
    return ties.index[0], table.sort_values("mean", ascending=False)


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
