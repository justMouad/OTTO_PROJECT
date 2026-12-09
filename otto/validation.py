"""Local validation split that mimics the Kaggle train/test split.

Last `days` days of train become pseudo-test sessions. Each is cut at a random point;
the events after the cut define the ground truth:
  clicks -> the next clicked aid, carts/orders -> every aid carted/ordered afterwards.
The covisitation matrices must be built from `fit` only (no leakage)."""
import numpy as np
import pandas as pd


def make_validation(train, days=7, seed=42):
    rng = np.random.default_rng(seed)
    cutoff = train["ts"].max() - days * 86400
    start = train.groupby("session")["ts"].transform("min")
    fit = train[train["ts"] < cutoff].reset_index(drop=True)
    val = train[start >= cutoff].copy()
    n = val.groupby("session")["ts"].transform("size")
    val = val[n >= 2].reset_index(drop=True)
    val["pos"] = val.groupby("session").cumcount()
    n = val.groupby("session")["pos"].transform("size").values
    sess = val["session"].unique()
    u = pd.Series(rng.random(len(sess)), index=sess).reindex(val["session"]).values
    cut = 1 + (u * (n - 1)).astype(int)                       # in [1, n-1]
    inp = val[val["pos"] < cut].drop(columns="pos").reset_index(drop=True)
    fut = val[val["pos"] >= cut]
    lab = [
        fut[fut["type"] == 0].groupby("session").head(1),                      # next click
        fut[fut["type"] == 1].drop_duplicates(["session", "aid"]),
        fut[fut["type"] == 2].drop_duplicates(["session", "aid"]),
    ]
    labels = pd.concat(lab)[["session", "type", "aid"]].reset_index(drop=True)
    return fit, inp, labels
