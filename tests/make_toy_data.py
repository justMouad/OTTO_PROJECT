"""Synthetic data in the exact Kaggle .jsonl format, to smoke-test the pipeline offline."""
import json, os, sys
import numpy as np

rng = np.random.default_rng(0)
OUT = sys.argv[1] if len(sys.argv) > 1 else "data/raw_toy"
os.makedirs(OUT, exist_ok=True)
T0 = 1659304800000
N_ITEMS, N_CL = 600, 30


def session(sid, t_start):
    cl = int(rng.integers(N_CL))
    items = np.where(np.arange(N_ITEMS) % N_CL == cl)[0]
    ev, t, carted = [], t_start, []
    for _ in range(int(rng.integers(2, 25))):
        aid = int(rng.choice(items)) if rng.random() < 0.85 else int(rng.integers(N_ITEMS))
        t += int(rng.integers(5, 400)) * 1000
        ev.append({"aid": aid, "ts": t, "type": "clicks"})
        if rng.random() < 0.15:
            ev.append({"aid": aid, "ts": t + 1000, "type": "carts"}); carted.append(aid)
        if carted and rng.random() < 0.06:
            ev.append({"aid": carted[-1], "ts": t + 2000, "type": "orders"})
    return {"session": sid, "events": ev}


def dump(name, n, t_lo, t_hi, first):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for i in range(n):
            f.write(json.dumps(session(first + i, T0 + int(rng.integers(t_lo, t_hi)) * 1000)) + "\n")


dump("train", 6000, 0, 28 * 86400, 0)
dump("test", 800, 28 * 86400, 35 * 86400, 100000)
print("toy data ->", OUT)
