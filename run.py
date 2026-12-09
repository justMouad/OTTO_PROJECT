"""CLI for the OTTO recommender pipeline. See README.md for the full walkthrough."""
import argparse
import pandas as pd
from otto import covisit, pipeline, ranker, validation
from otto.common import load_events, recall_at_20, write_submission
from otto.prepare import convert


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("prepare"); p.add_argument("--train"); p.add_argument("--test"); p.add_argument("--out", default="data/parquet")
    p = sp.add_parser("split"); p.add_argument("--train", default="data/parquet/train"); p.add_argument("--out", default="data/val"); p.add_argument("--days", type=int, default=7)
    p = sp.add_parser("covisit"); p.add_argument("--events", nargs="+", required=True); p.add_argument("--out", required=True); p.add_argument("--chunk", type=int, default=50_000)
    p = sp.add_parser("evaluate"); p.add_argument("--val", default="data/val"); p.add_argument("--art", default="artifacts/val"); p.add_argument("--models")
    p = sp.add_parser("train"); p.add_argument("--val", default="data/val"); p.add_argument("--art", default="artifacts/val"); p.add_argument("--out", default="models"); p.add_argument("--max-sessions", type=int, default=100_000)
    p = sp.add_parser("submit"); p.add_argument("--test", default="data/parquet/test"); p.add_argument("--art", default="artifacts/full"); p.add_argument("--models"); p.add_argument("--out", default="submission.csv")
    a = ap.parse_args()

    if a.cmd == "prepare":
        convert(a.train, f"{a.out}/train"); convert(a.test, f"{a.out}/test")
    elif a.cmd == "split":
        import os; os.makedirs(a.out, exist_ok=True)
        fit, inp, labels = validation.make_validation(load_events(a.train), days=a.days)
        fit.to_parquet(f"{a.out}/fit.parquet"); inp.to_parquet(f"{a.out}/inp.parquet"); labels.to_parquet(f"{a.out}/labels.parquet")
        print(f"fit events={len(fit):,} val sessions={inp.session.nunique():,} labels={len(labels):,}")
    elif a.cmd == "covisit":
        covisit.build_all(load_events(*a.events), a.out, chunk_sessions=a.chunk)
    elif a.cmd == "evaluate":
        inp, labels = load_events(f"{a.val}/inp.parquet"), pd.read_parquet(f"{a.val}/labels.parquet")
        print(recall_at_20(pipeline.predict(inp, a.art, a.models), labels))
    elif a.cmd == "train":
        inp, labels = load_events(f"{a.val}/inp.parquet"), pd.read_parquet(f"{a.val}/labels.parquet")
        mats, stats, popular = covisit.load(a.art)
        frame = ranker.training_frame(inp, labels, mats, stats, popular, max_sessions=a.max_sessions)
        ranker.train(frame, labels, a.out)
    elif a.cmd == "submit":
        write_submission(pipeline.predict(load_events(a.test), a.art, a.models), a.out)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
