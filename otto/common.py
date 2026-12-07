"""Shared constants, I/O helpers, metric and submission writer."""
import numpy as np
import pandas as pd

TYPE_IDS = {"clicks": 0, "carts": 1, "orders": 2}
TYPE_NAMES = ["clicks", "carts", "orders"]
METRIC_WEIGHTS = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}  # official weights
TOP_N = 20


def load_events(*paths):
    """Load one or more parquet files/dirs, sorted by (session, ts)."""
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    return df.sort_values(["session", "ts"], kind="stable").reset_index(drop=True)


def session_chunks(df, n_sessions):
    """Yield slices of a (session-sorted) events frame holding ~n_sessions sessions each."""
    sess = df["session"].values
    uniq = np.unique(sess)
    for i in range(0, len(uniq), n_sessions):
        lo = np.searchsorted(sess, uniq[i], "left")
        hi = np.searchsorted(sess, uniq[min(i + n_sessions, len(uniq)) - 1], "right")
        yield df.iloc[lo:hi]


def item_stats(events):
    c = events.groupby(["aid", "type"]).size().unstack(fill_value=0)
    c = c.reindex(columns=[0, 1, 2], fill_value=0)
    c.columns = ["i_clicks", "i_carts", "i_orders"]
    return c.reset_index()


def popular_items(events, n=50):
    return events["aid"].value_counts().head(n).index.values.astype("int32")


def recall_at_20(preds, labels):
    """preds / labels: long frames with columns session, type, aid (preds also has rank).
    Returns per-type recall@20 and the weighted OTTO score."""
    gt = labels.groupby(["session", "type"]).size().rename("n_gt").reset_index()
    hit = (preds.merge(labels, on=["session", "type", "aid"])
                .groupby(["session", "type"]).size().rename("hits").reset_index())
    r = gt.merge(hit, how="left", on=["session", "type"]).fillna({"hits": 0})
    r["recall"] = r["hits"] / r["n_gt"].clip(upper=TOP_N)
    per = r.groupby("type")["recall"].mean()
    out = {TYPE_NAMES[t]: float(per.get(t, 0.0)) for t in range(3)}
    out["score"] = sum(METRIC_WEIGHTS[k] * out[k] for k in METRIC_WEIGHTS)
    return out


def write_submission(preds, path):
    """Kaggle format: session_type,labels  (labels = 20 space-separated aids)."""
    p = preds.sort_values(["session", "type", "rank"])
    p = p.assign(aid=p["aid"].astype(str))
    g = p.groupby(["session", "type"])["aid"].agg(" ".join).reset_index()
    g["session_type"] = g["session"].astype(str) + "_" + g["type"].map(dict(enumerate(TYPE_NAMES)))
    g[["session_type", "aid"]].rename(columns={"aid": "labels"}).to_csv(path, index=False)
