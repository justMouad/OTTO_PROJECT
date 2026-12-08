"""Stage 1: candidate generation from co-visitation + session items, plus
features for the stage-2 LightGBM ranker, plus a heuristic (no-ML) ranker."""
import numpy as np
import pandas as pd
from .common import TOP_N

TYPE_W = {0: 1.0, 1: 6.0, 2: 3.0}
SRC = ["click", "buy", "c2b"]
N_CAND = 150

# weights of the per-session max-normalised scores for the no-ML baseline
HEUR = {
    0: {"click_n": 1.0, "c2b_n": 0.3, "buy_n": 0.1, "own_n": 0.5},
    1: {"buy_n": 0.6, "c2b_n": 0.6, "click_n": 0.3, "own_n": 0.6},
    2: {"buy_n": 1.0, "c2b_n": 0.5, "click_n": 0.2, "own_n": 0.8},
}


def seeds(inp, max_events=50, max_seeds=20):
    """Items of the session weighted by event type and recency."""
    ev = inp[["session", "aid", "ts", "type"]].sort_values(
        ["session", "ts"], ascending=[True, False], kind="stable")
    ev = ev.assign(rk=ev.groupby("session").cumcount())
    ev = ev[ev["rk"] < max_events]
    ev["w"] = ev["type"].map(TYPE_W) / np.log2(ev["rk"] + 2)
    s = ev.groupby(["session", "aid"], as_index=False)["w"].sum()
    s = s.sort_values(["session", "w"], ascending=[True, False], kind="stable")
    s = s[s.groupby("session").cumcount() < max_seeds]
    return s.rename(columns={"w": "w_seed"})


def _neighbours(sd, mat, name):
    m = sd.merge(mat, left_on="aid", right_on="aid_x")
    m["s"] = m["w_seed"] * m["w"]
    out = m.groupby(["session", "aid_y"])["s"].sum().rename(name)
    out.index.names = ["session", "aid"]
    return out


def candidate_table(inp, mats, popular, n_cand=N_CAND):
    sd = seeds(inp)
    parts = [_neighbours(sd, mats[k], k) for k in SRC]
    own = sd.set_index(["session", "aid"])["w_seed"].rename("own")
    cand = pd.concat(parts + [own], axis=1).fillna(0).astype("float32")
    mx = cand.groupby(level=0).transform("max").replace(0, 1)
    norm = (cand / mx).add_suffix("_n")
    cand = pd.concat([cand, norm], axis=1)
    cand["comb"] = norm.sum(axis=1)
    cand = cand.reset_index()
    cand = cand.sort_values(["session", "comb"], ascending=[True, False], kind="stable")
    cand = cand[cand.groupby("session").cumcount() < n_cand]

    # pad short sessions with globally popular items
    cnt = cand.groupby("session").size()
    short = cnt[cnt < TOP_N].index
    if len(short):
        ps = pd.MultiIndex.from_product([short, popular], names=["session", "aid"]).to_frame(index=False)
        ps = ps.merge(cand[["session", "aid"]], how="left", on=["session", "aid"], indicator=True)
        ps = ps[ps["_merge"] == "left_only"].drop(columns="_merge")
        cand = pd.concat([cand, ps], ignore_index=True).fillna(0)
        cand = cand.sort_values(["session", "comb"], ascending=[True, False], kind="stable")
    cand["comb_rank"] = cand.groupby("session").cumcount().astype("float32")
    return cand.reset_index(drop=True)


def add_features(cand, inp, stats):
    tc = (inp.groupby(["session", "type"]).size().unstack(fill_value=0)
             .reindex(columns=[0, 1, 2], fill_value=0))
    tc.columns = ["s_clicks", "s_carts", "s_orders"]
    g = inp.groupby("session")
    sf = tc.join(pd.DataFrame({
        "s_n": g.size(), "s_dur": g["ts"].max() - g["ts"].min(), "s_last_ts": g["ts"].max(),
        "s_uniq": g["aid"].nunique(), "s_last_type": g["type"].last()}))
    cand = cand.merge(sf.reset_index(), on="session", how="left")

    ic = (inp.groupby(["session", "aid", "type"]).size().unstack(fill_value=0)
             .reindex(columns=[0, 1, 2], fill_value=0))
    ic.columns = ["si_clicks", "si_carts", "si_orders"]
    ic = ic.join(inp.groupby(["session", "aid"])["ts"].max().rename("si_last_ts"))
    cand = cand.merge(ic.reset_index(), on=["session", "aid"], how="left")
    cand[["si_clicks", "si_carts", "si_orders"]] = cand[["si_clicks", "si_carts", "si_orders"]].fillna(0)
    cand["si_gap"] = cand["s_last_ts"] - cand["si_last_ts"]          # NaN = never seen in session
    cand = cand.drop(columns=["si_last_ts", "s_last_ts"])

    cand = cand.merge(stats, on="aid", how="left")
    for c in ("i_clicks", "i_carts", "i_orders"):
        cand[c] = cand[c].fillna(0)
    cand["i_cart_rate"] = cand["i_carts"] / (cand["i_clicks"] + 1)
    cand["i_order_rate"] = cand["i_orders"] / (cand["i_clicks"] + 1)
    for c in ("i_clicks", "i_carts", "i_orders"):
        cand[c] = np.log1p(cand[c])
    return cand


def feature_columns(df):
    return [c for c in df.columns if c not in ("session", "aid", "label")]


def heuristic_scores(cand, t):
    return sum(w * cand[c] for c, w in HEUR[t].items())


def top_k(cand, score, t, k=TOP_N):
    d = cand[["session", "aid"]].assign(score=np.asarray(score))
    d = d.sort_values(["session", "score"], ascending=[True, False], kind="stable")
    d = d[d.groupby("session").cumcount() < k]
    d["rank"] = d.groupby("session").cumcount()
    d["type"] = t
    return d[["session", "type", "aid", "rank"]]
