"""Convert the Kaggle .jsonl files into compact parquet parts (int32 / int8)."""
import json, os
import numpy as np
import pandas as pd
from .common import TYPE_IDS


def convert(src, out_dir, chunk_sessions=200_000):
    os.makedirs(out_dir, exist_ok=True)
    s, a, t, ty = [], [], [], []
    part, n = 0, 0

    def flush():
        nonlocal part, s, a, t, ty
        if not s:
            return
        pd.DataFrame({
            "session": np.asarray(s, dtype="int32"),
            "aid": np.asarray(a, dtype="int32"),
            "ts": np.asarray(t, dtype="int32"),       # seconds
            "type": np.asarray(ty, dtype="int8"),
        }).to_parquet(os.path.join(out_dir, f"part-{part:04d}.parquet"))
        part += 1
        s, a, t, ty = [], [], [], []

    with open(src) as f:
        for line in f:
            r = json.loads(line)
            sid = r["session"]
            for e in r["events"]:
                s.append(sid); a.append(e["aid"]); t.append(e["ts"] // 1000); ty.append(TYPE_IDS[e["type"]])
            n += 1
            if n % chunk_sessions == 0:
                flush()
    flush()
    print(f"{src}: {n} sessions -> {out_dir} ({part} parts)")
