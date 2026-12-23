"""Controlled repeated-event study in embedding space. No video QA scores."""
import csv
from pathlib import Path
import numpy as np
from selector import select, normalize

OUT = Path("results")
N = 128


def sequence(seed):
    rng = np.random.default_rng(seed)
    # Eight contiguous background shots. Four appearances of the same target.
    q = np.eye(32)[0]
    shots = normalize(rng.normal(size=(8, 32)))
    x = np.repeat(shots, 16, axis=0)
    events = []
    for start in range(0, N, 32):
        t = start + rng.integers(2, 24)
        span = np.arange(t, t + rng.integers(3, 7))
        x[span] = q + rng.normal(size=32) * 0.045
        events.append(span)
    return normalize(x + rng.normal(size=x.shape) * 0.025), q, events


def run():
    OUT.mkdir(exist_ok=True)
    rows = []
    for seed in range(100):
        x, q, events = sequence(seed)
        for k in [4, 8, 16, 32]:
            for name, ids in [
                ("Uniform", np.linspace(0, N-1, k).round().astype(int)),
                ("TopK", np.argsort(-(x @ q))[:k]),
                ("GIFT", select(x, q, k, seed=seed)),
                ("GIFT+time", select(x, q, k, seed=seed, temporal=0.5)),
            ]:
                hits = [np.isin(e, ids).any() for e in events]
                precision = np.isin(ids, np.concatenate(events)).mean()
                rows.append([seed,k,name,np.mean(hits),int(all(hits)),precision,
                             " ".join(map(str, sorted(ids)))])
    with (OUT/"trials.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","budget","method","coverage","all_hit","precision","frame_ids"])
        w.writerows(rows)
    with (OUT/"summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["budget","method","coverage_pct","all_hit_pct","precision_pct"])
        for k, name in dict.fromkeys((r[1],r[2]) for r in rows):
            values = [r[3:6] for r in rows if r[1:3] == [k,name]]
            line = [k,name,*np.round(np.mean(values, axis=0)*100, 3)]
            w.writerow(line)


if __name__ == "__main__":
    run()
