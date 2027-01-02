"""Episode recall and a paired role relation. Never train on a query's own pair."""

import numpy as np


def centered(x, ids):
    y = x - x[ids].mean(0)
    norm = np.linalg.norm(y, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or norm.min() <= 0:
        raise ValueError("Degenerate representation")
    return y / norm


def scores(record, context):
    if any(
        x.ndim != 2 or len(x) != 104 or x.dtype != np.float64 for x in (record, context)
    ):
        raise ValueError("Expected 104 release encodings, double precision")
    attend = np.zeros((104, 40))
    relation = np.empty(104)
    coeff = np.zeros((104, 20))
    for i in range(21):
        train = np.arange(20)
        train = train[train != i]
        ids = (2 * train[:, None] + np.arange(2)).ravel()
        queries = np.arange(2 * i, 2 * i + 2 if i < 20 else 104)
        z = centered(record, ids)
        act = 8 * z[queries] @ z[ids].T
        exp = np.exp(act - act.max(1, keepdims=True))
        attend[np.ix_(queries, ids)] = exp / exp.sum(1, keepdims=True)
        ctx = centered(context, ids)
        delta = ctx[2 * train] - ctx[2 * train + 1]
        weight = np.linalg.solve(
            delta @ delta.T + 0.25 * np.eye(len(train)), np.full(len(train), 2.0)
        )
        coeff[np.ix_(queries, train)] = weight
        relation[queries] = ctx[queries] @ (delta.T @ weight)
    episode = attend @ np.tile([1.0, -1.0], 20)
    return {
        "episode": episode,
        "relation": relation,
        "attention": attend,
        "coeff": coeff,
    }


def features(x):
    record = x["record"].astype(float)
    context = x["mlpInput"].astype(float).mean(1)
    memory = scores(record, context)
    logits = x["logits"].astype(float)
    raw = (logits[:, 0, 0] - logits[:, 0, 1] - logits[:, 1, 0] + logits[:, 1, 1]) / 2
    values = np.column_stack((raw, memory["episode"], memory["relation"]))
    scale = np.sqrt(np.mean(values[:40] ** 2, axis=0))
    if not (scale > 0).all():
        raise ValueError("Degenerate training feature")
    return {**memory, "raw": raw, "scale": scale, "features": values / scale}
