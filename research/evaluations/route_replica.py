"""Independent NumPy calculation of relation-guided repeated processing."""

import numpy as np


def _softmax(x):
    mass = np.exp(x - x.max(axis=-1, keepdims=True))
    return mass / mass.sum(axis=-1, keepdims=True)


def replica(old, recent, tasks, probes, fees, weights):
    """Return state probabilities, executed depths and initial routing scores."""
    w = {key: np.asarray(value, dtype=np.float64) for key, value in weights.items()}

    def linear(key, x):
        return x @ w[key + ".weight"].T + w.get(key + ".bias", 0.0)

    errors = (1.0 - np.asarray(old, dtype=np.float64)).sum(axis=1)
    new_errors = (1.0 - np.asarray(recent, dtype=np.float64)).sum(axis=1)
    batch, states = errors.shape
    if states != 64 or batch % 64:
        raise ValueError("Expected 64 states and complete batches of 64 cases")
    minimum = errors.min(axis=1, keepdims=True)
    z = errors - minimum
    local = np.stack(
        (
            z / 4,
            new_errors / 4,
            np.broadcast_to(minimum / 4, z.shape),
            (z + new_errors) / 8,
        ),
        axis=-1,
    )
    neighbors = np.arange(states)[:, None] ^ (1 << np.arange(6))
    adjacent = z[:, neighbors]
    attention = _softmax(-np.exp(w["sharp"]) * adjacent)
    gap = (z - (attention * adjacent).sum(axis=-1)) / 4
    spread = np.square(attention).sum(axis=-1) - 1 / 6
    context = np.stack((gap, spread), axis=-1)
    baseline = -np.exp(w["scale"]) * (z + new_errors)

    def block(h, features, links, hints, scores):
        message = np.einsum("bsi,bsij->bsj", links, h[:, neighbors, :])
        memory = np.concatenate((message, hints), axis=-1)
        hidden = np.tanh(
            linear("local", features) + linear("self_map", h) + linear("read", memory)
        )
        return hidden, _softmax(scores + linear("out", hidden).squeeze(-1))

    h, p = block(np.zeros((batch, states, 12)), local, attention, context, baseline)
    features = np.concatenate(
        (
            np.einsum("bs,bsj->bj", p, h),
            1 - np.square(p).sum(axis=-1, keepdims=True),
            np.einsum("bs,bjs->bj", p, tasks),
            np.einsum("bs,bjs->bj", p, probes),
            np.asarray(fees, dtype=np.float64),
        ),
        axis=-1,
    )
    rank = linear("gate2", np.tanh(linear("gate1", features))).squeeze(-1)
    within = np.argsort(-rank.reshape(-1, 64), axis=1, kind="stable")[:, :32]
    selected = (within + np.arange(0, batch, 64)[:, None]).ravel()
    depth = np.ones(batch, dtype=np.int64)
    # Compact the batch before both extra steps, including the neighbor gathers.
    active = h[selected]
    fixed = (
        local[selected],
        attention[selected],
        context[selected],
        baseline[selected],
    )
    for _ in range(2):
        active, updated = block(active, *fixed)
        depth[selected] += 1
    p[selected] = updated
    return p, depth, rank
