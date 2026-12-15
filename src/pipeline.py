"""Shared preprocessing for all three models (Elif).

All steps are fitted on the training folds only, because the preprocessor is
the first step of an sklearn Pipeline that is fitted per fold.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Nominal features (codes or labels): one-hot encoding
CAT_COLS = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
# Right-skewed counts, durations and PageValues: log(1+x), then standardization
LOG_COLS = ["Administrative", "Administrative_Duration", "Informational",
            "Informational_Duration", "ProductRelated", "ProductRelated_Duration", "PageValues"]
# Rates in [0, 0.2] and SpecialDay: standardization only
NUM_COLS = ["BounceRates", "ExitRates", "SpecialDay"]
# Binary feature: one 0/1 column
BIN_COLS = ["Weekend"]

# Months as they are spelled in the data (note: "June", not "Jun"; no Jan, no Apr)
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

ALL_COLS = CAT_COLS + LOG_COLS + NUM_COLS + BIN_COLS


def check_columns(X, drop=()):
    """Every column of X must be in a group or in drop.

    ColumnTransformer silently ignores columns that are in no group, so a renamed
    or new column would otherwise disappear without an error.
    """
    unknown = set(drop) - set(ALL_COLS)
    assert not unknown, f"drop contains unknown columns: {sorted(unknown)}"
    missing = set(ALL_COLS) - set(X.columns)
    assert not missing, f"X is missing columns: {sorted(missing)}"
    extra = set(X.columns) - set(ALL_COLS)
    assert not extra, f"Columns in no group (would be dropped silently): {sorted(extra)}"


def make_preprocessor(drop=()):
    """Shared preprocessing.

    drop: columns to leave out, e.g. ["PageValues"] (decision D1)
          or ["Month"] for the temporal split (decision D2).
    """
    def keep(cols):
        return [c for c in cols if c not in drop]

    log_then_scale = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), keep(CAT_COLS)),
        ("log", log_then_scale, keep(LOG_COLS)),
        ("num", StandardScaler(), keep(NUM_COLS)),
        ("bin", OneHotEncoder(drop="if_binary", sparse_output=False), keep(BIN_COLS)),
    ])


def make_pipeline(model, drop=()):
    """Preprocessing followed by a model, fitted as one object."""
    return Pipeline([("prep", make_preprocessor(drop)), ("model", model)])
