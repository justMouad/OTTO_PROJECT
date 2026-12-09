"""Inference: candidates -> (heuristic | LightGBM) -> top-20 per session and type."""
import pandas as pd
from . import covisit
from .candidates import add_features, candidate_table, heuristic_scores, top_k
from .common import session_chunks
from .ranker import load_models


def predict(inp, art_dir, model_dir=None, chunk_sessions=20_000):
    mats, stats, popular = covisit.load(art_dir)
    feats = boosters = None
    if model_dir:
        feats, boosters = load_models(model_dir)
    out = []
    for ch in session_chunks(inp, chunk_sessions):
        cand = candidate_table(ch, mats, popular)
        if boosters:
            cand = add_features(cand, ch, stats)
        for t in range(3):
            score = boosters[t].predict(cand[feats]) if boosters else heuristic_scores(cand, t)
            out.append(top_k(cand, score, t))
    return pd.concat(out, ignore_index=True)
