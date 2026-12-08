"""Stage 2: one LightGBM LambdaRank model per target (clicks / carts / orders)."""
import json, os
import lightgbm as lgb
import numpy as np
import pandas as pd
from .candidates import add_features, candidate_table, feature_columns
from .common import TYPE_NAMES, session_chunks

PARAMS = dict(objective="lambdarank", learning_rate=0.05, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_estimators=400,
              lambdarank_truncation_level=20, verbose=-1)


def training_frame(inp, labels, mats, stats, popular, max_sessions=100_000, chunk_sessions=10_000, seed=0):
    """Candidates + features + labels for (a sample of) the validation sessions."""
    rng = np.random.default_rng(seed)
    sess = inp["session"].unique()
    if len(sess) > max_sessions:
        keep = set(rng.choice(sess, max_sessions, replace=False))
        inp = inp[inp["session"].isin(keep)]
    parts = []
    for ch in session_chunks(inp, chunk_sessions):
        parts.append(add_features(candidate_table(ch, mats, popular), ch, stats))
    return pd.concat(parts, ignore_index=True)


def train(frame, labels, out_dir, valid_frac=0.2, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    feats = feature_columns(frame)
    rng = np.random.default_rng(seed)
    for t, name in enumerate(TYPE_NAMES):
        lab = labels[labels["type"] == t][["session", "aid"]].assign(label=1)
        d = frame.merge(lab, on=["session", "aid"], how="left")
        d["label"] = d["label"].fillna(0).astype("int8")
        pos_sessions = d.loc[d["label"] == 1, "session"].unique()
        d = d[d["session"].isin(pos_sessions)].sort_values("session", kind="stable")
        va = set(rng.choice(pos_sessions, max(1, int(len(pos_sessions) * valid_frac)), replace=False))
        m = d["session"].isin(va)
        tr, vl = d[~m], d[m]
        grp = lambda x: x.groupby("session", sort=False).size().values
        model = lgb.LGBMRanker(**PARAMS)
        model.fit(tr[feats], tr["label"], group=grp(tr),
                  eval_set=[(vl[feats], vl["label"])], eval_group=[grp(vl)], eval_at=[20],
                  callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(100)])
        model.booster_.save_model(os.path.join(out_dir, f"lgb_{name}.txt"))
        print(f"{name}: {len(pos_sessions)} sessions with positives, best_iter={model.best_iteration_}")
    json.dump(feats, open(os.path.join(out_dir, "features.json"), "w"))


def load_models(model_dir):
    feats = json.load(open(os.path.join(model_dir, "features.json")))
    return feats, [lgb.Booster(model_file=os.path.join(model_dir, f"lgb_{n}.txt")) for n in TYPE_NAMES]
