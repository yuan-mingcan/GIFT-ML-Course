"""Independent NumPy implementation of Ma et al., GIFT (CVPR 2026)."""
import numpy as np


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected nonempty finite feature matrix")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def select(frames, query, k, group=9, seed=0, temporal=0.0):
    """Return frame IDs in selection order. Sort before video inference."""
    x, q = normalize(frames), normalize(np.atleast_2d(query))
    if group < 1 or k < 0 or temporal < 0:
        raise ValueError("invalid budget, group size or temporal weight")
    rng = np.random.default_rng(seed)
    ids = np.arange(len(x))
    scores = (x @ q.T).mean(axis=1)
    picked = []
    while len(ids) and len(picked) < k:
        take = min(group, k - len(picked))
        if take >= len(ids):
            picked.extend(ids.tolist())
            break
        r = scores[ids] + 1e-6 * rng.random(len(ids), dtype=np.float32)
        r = (r - r.min()) / (np.ptp(r) + 1e-6)
        dist = np.maximum(1 - x[ids] @ x[ids].T, 1e-6)
        if temporal:
            # Course extension: visually similar frames far apart may be distinct events.
            gap = abs(ids[:, None] - ids[None, :]) / max(len(x)-1, 1)
            dist = dist + temporal * gap
        diversity = np.where(r[None, :] > r[:, None], dist, dist.max()).min(axis=1)
        winners = np.argsort(-r * diversity, kind="stable")[:take]
        picked.extend(ids[winners].tolist())
        ids = np.delete(ids, winners)
    return np.asarray(picked, dtype=int)
