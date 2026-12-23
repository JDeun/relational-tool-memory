"""R9409. Upper bounds on locating and correcting one stale cache record."""

import numpy as np
import rtm_repair_memodaymirrorbound_data as m


def integrate(prob, choice):
    alternate = prob[..., np.arange(128)[:, None] ^ m.BITS]
    if (prob < 0).any() or not np.allclose(prob.sum(-1), 1, rtol=0, atol=1e-12):
        raise ValueError("Invalid distribution")
    reach = alternate.max(-1).sum(-1) / 7
    value = (alternate - prob[..., None]) / 14
    best = np.maximum(value.max(-1), 0).sum(-1)
    selected = choice[:, None, :, None] == np.arange(7)
    strict = (value * selected).sum((-1, -2))
    random = (value.mean(-1) * (choice[:, None] >= 0)).sum(-1)
    return np.stack([reach, best, strict, random], -1)


def report():
    data = m.read(9408)
    metrics = integrate(data["prob"], data["choice"])
    full = data["affected"].all(1)
    count = np.array([len(full), full.sum(), (~full).sum()])
    means = np.stack(
        [
            metrics[idx].mean(0) if np.any(idx) else np.zeros((6, 4))
            for idx in (np.ones_like(full), full, ~full)
        ]
    )
    return {
        "run": 9409,
        "registration": m.REG,
        "sources": [m.PINS[9408]],
        "layout": "History, world and metric. Conditional first-stale hit upper bound, symmetric net with known world, strict net, eligible random net. Means by all, seven affected and fewer affected. Ignore rows of count zero.",
    }, {"metrics": metrics, "count": count, "means": means}


if __name__ == "__main__":
    m.io.save(m.file(9409, "score"), *report())
