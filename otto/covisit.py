"""Co-visitation matrices (the classic strong baseline for OTTO).

click : any two events within 24h, weight grows with recency   (aid -> similar aids)
buy   : carts/orders pairs within 14 days, weight 1            (what gets bought together)
c2b   : click -> later/earlier cart|order within 24h           (what a viewed item leads to)
Only the last MAX_EV events of each session are used (bounds the self-join)."""
import os
import numpy as np
import pandas as pd
from .common import session_chunks

MAX_EV = 30
KINDS = ("click", "buy", "c2b")
DAY = 86400


def _pairs(ev, kind, tmin, tmax):
    ev = ev.sort_values(["session", "ts"], ascending=[True, False], kind="stable")
    ev = ev[ev.groupby("session").cumcount() < MAX_EV]
    if kind == "buy":
        ev = ev[ev["type"] > 0]
    a = ev[["session", "aid", "ts", "type"]]
    m = a.merge(a, on="session", suffixes=("_x", "_y"))
    m = m[m["aid_x"] != m["aid_y"]]
    dt = (m["ts_x"] - m["ts_y"]).abs()
    if kind == "click":
        m = m[dt < DAY]
        later = np.maximum(m["ts_x"], m["ts_y"])
        w = 1 + 3 * (later - tmin) / max(tmax - tmin, 1)
    elif kind == "buy":
        m = m[dt < 14 * DAY]
        w = pd.Series(1.0, index=m.index)
    else:  # c2b
        m = m[(dt < DAY) & (m["type_x"] == 0) & (m["type_y"] > 0)]
        w = m["type_y"].map({1: 1.0, 2: 3.0})
    return (m.assign(w=w.astype("float32"))
             .groupby(["aid_x", "aid_y"], as_index=False)["w"].sum())


def build(events, kind, top_k=100, chunk_sessions=50_000):
    tmin, tmax = int(events["ts"].min()), int(events["ts"].max())
    acc = []
    for i, ch in enumerate(session_chunks(events, chunk_sessions)):
        acc.append(_pairs(ch, kind, tmin, tmax))
        if len(acc) >= 20:
            acc = [pd.concat(acc).groupby(["aid_x", "aid_y"], as_index=False)["w"].sum()]
    out = pd.concat(acc).groupby(["aid_x", "aid_y"], as_index=False)["w"].sum()
    out = out.sort_values(["aid_x", "w"], ascending=[True, False])
    return out[out.groupby("aid_x").cumcount() < top_k].reset_index(drop=True)


def build_all(events, out_dir, **kw):
    from .common import item_stats, popular_items
    os.makedirs(out_dir, exist_ok=True)
    for k in KINDS:
        build(events, k, **kw).to_parquet(os.path.join(out_dir, f"covisit_{k}.parquet"))
        print("built", k)
    item_stats(events).to_parquet(os.path.join(out_dir, "item_stats.parquet"))
    np.save(os.path.join(out_dir, "popular.npy"), popular_items(events))


def load(art_dir, per_item=30):
    mats = {}
    for k in KINDS:
        m = pd.read_parquet(os.path.join(art_dir, f"covisit_{k}.parquet"))
        mats[k] = m[m.groupby("aid_x").cumcount() < per_item]
    return (mats, pd.read_parquet(os.path.join(art_dir, "item_stats.parquet")),
            np.load(os.path.join(art_dir, "popular.npy")))
