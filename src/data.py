"""Loading the data and the shared train/test split and CV folds.

Everyone loads the data with load_data(), so that the row positions match
the indices stored in data/splits.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

UCI_ID = 468  # Online Shoppers Purchasing Intention (UCI)


def load_data():
    """Fetch the UCI data, remove the 125 exact duplicates and reset the row index.

    The row order after reset_index(drop=True) is the one the split indices refer to.
    """
    from ucimlrepo import fetch_ucirepo

    data = fetch_ucirepo(id=UCI_ID)
    df = pd.concat([data.data.features, data.data.targets], axis=1)
    return df.drop_duplicates().reset_index(drop=True)


def split_xy(df):
    """Features X (DataFrame) and target y (0/1 numpy array)."""
    return df.drop(columns="Revenue"), df["Revenue"].astype(int).to_numpy()


def load_splits(path):
    """Load splits.json: seed, train_idx, test_idx and 5 folds (lists of row positions)."""
    with open(Path(path)) as f:
        splits = json.load(f)
    splits["train_idx"] = np.array(splits["train_idx"])
    splits["test_idx"] = np.array(splits["test_idx"])
    return splits


def check_alignment(df, splits):
    """Raise an error if the data does not match the split file or the split is broken."""
    assert len(df) == splits["n_rows"], f"Expected {splits['n_rows']} rows, got {len(df)}"
    y = df["Revenue"].astype(int).to_numpy()
    assert y[splits["train_idx"]].sum() == 1526, "Train buyers != 1526: row order differs"
    assert y[splits["test_idx"]].sum() == 382, "Test buyers != 382: row order differs"

    # Integrity of the split itself
    train, test = set(splits["train_idx"].tolist()), set(splits["test_idx"].tolist())
    assert not train & test, "Train and test overlap"
    assert train | test == set(range(len(df))), "Train + test do not cover all rows"
    val_union = set()
    for k, fold in enumerate(splits["folds"], start=1):
        fold_train, fold_val = set(fold["train"]), set(fold["val"])
        assert not fold_train & fold_val, f"Fold {k}: training and validation overlap"
        assert fold_train | fold_val == train, f"Fold {k}: does not cover train_idx"
        assert not val_union & fold_val, f"Fold {k}: validation rows reused"
        val_union |= fold_val
    assert val_union == train, "Validation folds together != train_idx"
