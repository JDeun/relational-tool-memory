"""R7516. Exact finite-sample advantage limits for any shared source decision."""

import numpy as np
import rtm_repair_memocap_policy as p

io, PINS = p.io, p.PINS
LOCK = "6d94182ebd2833dceaf7d563dbc9866a803c3dcce828b52aaedf8cbc00c17d6a"
COMMIT = "0535944226de89481ce1857cd75da67edcd8ffcc"
DEST = p.file(7516, "score")


def bounds(delta, mention):
    # Each unit contains signed half-point gains, conditional on reading.
    def positive(t):
        return np.maximum(t, 0).reshape(2, -1, 4).sum(1)

    individual = positive(delta)
    slip = positive(delta.sum(6))
    cells = delta.sum((5, 6))
    alias = positive(cells)
    first = mention[:, :, None, :] == np.arange(2)[:, None]
    groups = []
    for mask in (first, ~first):
        chosen = (cells * mask[None, ..., None]).sum((3, 4))
        groups.append(chosen[:, :16] + chosen[:, 16:])
    style = positive(np.maximum(*groups))
    upper = np.stack([style, alias, slip, individual], axis=1) / 2048
    if (np.diff(upper, axis=1) < 0).any():
        raise ValueError("Non-nested gate classes")
    return upper


def evaluate(z):
    r, g, c, m = (z[k] for k in ("read", "source", "copy", "mention"))
    if (
        r.shape != (2, 32, 2, 2, 2, 2, 2, 5)
        or r.dtype.kind != "i"
        or not np.isin(r, (-1, 0, 1)).all()
        or g.shape != (2, 32, 2, 2, 2, 5)
        or g.dtype.kind != "b"
        or not (c == [1, -1]).all()
        or m.shape != (32, 2, 2)
        or not np.isin(m, (0, 1)).all()
    ):
        raise ValueError("Invalid source policy")
    key = np.where(
        np.eye(2, dtype=bool)[:, :, None, None], [1, -1], np.array([1, -1])[:, None]
    )
    votes = np.where(
        g[..., None, None, :, None],
        r[..., None, :],
        c[None, :, None, None, None, :, None, None, None],
    )
    points = 1 + votes * key[..., None, None]
    accuracy = points.mean((1, 2, 3, 4, 5, 6)) / 2
    delta = (r[..., :1] - r[..., 1:]) * key[..., None]
    upper = bounds(delta, m)
    diff = accuracy[..., :1] - accuracy[..., 1:]
    if (diff > upper[:, 1:2]).any():
        raise ValueError("Exceeds bound for shared gate")
    return {
        "accuracy": accuracy,
        "upper": upper,
        "excluded": (upper.min(-1) < 0.02),
        "perfectFails": (diff[:, -1].min(-1) < 0.02),
    }


def report():
    if LOCK != PINS[7515]:
        raise ValueError("Unfrozen assignment")
    return {
        "run": 7516,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Five shared gates by five readers. Optimistic per-comparator bounds for four source decision classes: style, alias, slip, per-judgment.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
