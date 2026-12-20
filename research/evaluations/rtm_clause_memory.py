"""Separate role and event memories over actual frozen record representations."""

import numpy as np


def retrieve(record, index):
    x = np.asarray(record, dtype=float)
    if (
        x.ndim != 2
        or len(x) != 192
        or not np.isfinite(x).all()
        or index.shape != (192, 2, 2)
        or index.dtype.kind not in "iu"
        or index.min() < 0
        or index.max() >= 192
    ):
        raise ValueError("Invalid phrase lookup")
    pairs = index[:64:4]
    if len(np.unique(pairs)) != 64:
        raise ValueError("Repeated training phrase")
    episode = np.empty((192, 2))
    relation = np.empty((192, 2))
    attn = np.zeros((192, 2, 2, 32))
    coef = np.zeros((17, 2, 16))
    for i in range(17):
        train = np.arange(16)
        train = train[train != i]
        ids = (2 * train[:, None] + np.arange(2)).ravel()
        query = np.arange(4 * i, 4 * i + 4 if i < 16 else 192)
        for axis in range(2):
            use = pairs[train, axis].ravel()
            if np.intersect1d(use, index[query].ravel()).size:
                raise ValueError("Retrieved own context")
            z = x - x[use].mean(0)
            norms = np.linalg.norm(z, axis=-1, keepdims=True)
            if norms.min() <= 0:
                raise ValueError("Undefined cosine")
            z /= norms
            memory = z[use]
            requests = z[index[query, axis]]
            sim = 8 * requests @ memory.T
            exp = np.exp(sim - sim.max(-1, keepdims=True))
            alpha = exp / exp.sum(-1, keepdims=True)
            attn[np.ix_(query, [axis], [0, 1], ids)] = alpha[:, None]
            vote = alpha @ np.tile([1.0, -1.0], len(train))
            contrasts = memory[::2] - memory[1::2]
            dual = np.linalg.solve(
                contrasts @ contrasts.T + 0.25 * np.eye(len(train)),
                np.full(len(train), 2.0),
            )
            coef[i, axis, train] = dual
            pred = requests @ (contrasts.T @ dual)
            episode[query, axis] = vote[:, 0] - vote[:, 1]
            relation[query, axis] = pred[:, 0] - pred[:, 1]
    raw = np.stack([episode, relation])
    scale = np.sqrt((raw[:, :64] ** 2).mean(1, keepdims=True))
    if scale.min() <= 0:
        raise ValueError("Uninformative training memory")
    normalized = raw / scale
    axes = np.tanh(np.concatenate((normalized.mean(0, keepdims=True), normalized)))
    return {
        "episode": episode,
        "relation": relation,
        "attention": attn,
        "coeff": coef,
        "scale": scale[:, 0],
        "axes": axes,
    }
