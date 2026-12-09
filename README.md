# OTTO – Multi-Objective Recommender System (Kaggle)

Predict, for each test session, the next **click** (20 aids), and the **carts** / **orders** (20 aids each).
Score = 0.10·R@20(clicks) + 0.30·R@20(carts) + 0.60·R@20(orders).

## Approach (2 stages)
1. **Candidates** – three co-visitation matrices (`click`, `buy`, `c2b`) + the session's own items
   (weighted by event type and recency) -> top 150 candidates per session. Alone, with hand-tuned weights, this is the baseline.
2. **Ranker** – one LightGBM LambdaRank model per target (clicks/carts/orders) using co-visit scores,
   item popularity / cart & order rates, session stats and session-item interactions.

## Setup
```
pip install -r requirements.txt
# download the data (needs your Kaggle API token + accepting the rules):
kaggle competitions download -c otto-recommender-system -p data/raw && unzip data/raw/*.zip -d data/raw
```
Needs roughly 32–64 GB RAM for the full data. Lower `--chunk` (covisit) if you run out of memory.

## Run
```
python run.py prepare  --train data/raw/train.jsonl --test data/raw/test.jsonl --out data/parquet
python run.py split                                   # last 7 days of train -> local validation
python run.py covisit  --events data/val/fit.parquet --out artifacts/val
python run.py evaluate                                # baseline local score
python run.py train                                   # LightGBM rankers -> models/
python run.py evaluate --models models                # ranker local score

# final: matrices from train + test, then predict test
python run.py covisit  --events data/parquet/train data/parquet/test --out artifacts/full
python run.py submit   --models models --out submission.csv
kaggle competitions submit -c otto-recommender-system -f submission.csv -m "covisit + lgbm"
```
(`submit` without `--models` writes the heuristic baseline.)

## Smoke test without the real data
```
python tests/make_toy_data.py data/raw_toy   # then run the same commands on the toy paths
```

## Ideas to climb the leaderboard
More matrices (different windows/weights), item2vec/word2vec & ALS/BPR candidates, more neighbours per item,
more ranker training sessions (`--max-sessions`), item-item features such as seed-to-candidate similarity,
tuned LightGBM params, blending/ensembling.

## Caveats
- Hyper-parameters (weights, windows, `MAX_EV`, `N_CAND`) are sensible starting points, not tuned on the real data.
- The ranker's toy score is measured on the same sessions it trained on, so only trust local scores from a proper held-out split.
