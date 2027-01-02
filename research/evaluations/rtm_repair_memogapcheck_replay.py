"""Independent replay of held-out family calibration and response gaps."""

from itertools import product

import numpy as np

_TOL = 1e-12
_BETAS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)


def _profiles(bits, train, group, choice):
    if (
        bits.shape != (256, 8, 5)
        or bits.dtype.kind not in "biu"
        or not np.isin(bits, (0, 1)).all()
        or train.shape != (128, 8)
        or train.dtype.kind not in "biuf"
        or not np.isin(train, (0, 1)).all()
    ):
        raise ValueError("Expected binary states and training decisions")
    for values, upper in ((group, 16), (choice, 8)):
        if (
            values.shape != (128,)
            or values.dtype.kind not in "iu"
            or not ((0 <= values) & (values < upper)).all()
        ):
            raise ValueError("Invalid family or query index")

    states = list(product((0, 1), repeat=3))
    rules = {}
    for feature in (
        lambda q, m, p: q,
        lambda q, m, p: m,
        lambda q, m, p: p,
        lambda q, m, p: m == p,
    ):
        for invert in (0, 1):
            rules[tuple(feature(*state) ^ invert for state in states)] = len(rules)

    profiles = np.empty((128, 8), dtype=np.int64)
    labels = np.empty(128, dtype=np.int64)
    for i, rows in enumerate(bits):
        indices = [states.index((qty, a != b, c != d)) for a, b, c, d, qty in rows]
        if len(set(indices)) != 8:
            raise ValueError("Each sentence needs all eight states")
        if i < 128:
            profiles[i, indices] = train[i]
            label = rules.get(tuple(profiles[i]))
            if label is None:
                raise ValueError("Unknown training rule")
            labels[i] = label
    for family in range(16):
        if sorted(labels[group == family]) != list(range(8)):
            raise ValueError("Every family must contain one of each rule")
    return profiles, labels


def _unit(row):
    norm = np.linalg.norm(row)
    return row / norm if norm > _TOL else np.zeros_like(row)


def _directions(emb):
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or emb.shape[1] == 0
        or emb.dtype.kind != "f"
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Invalid sentence embeddings")
    unit = np.stack([_unit(row) for row in emb.astype(np.float64)])
    center = unit[:128].mean(axis=0)
    return np.stack([_unit(row - center) for row in unit])


def replay(emb, bits, train, group, choice):
    """Calibrate on training families alone and recover each query's unsigned gap."""
    profiles, labels = _profiles(bits, train, group, choice)
    vectors = _directions(emb)
    cosine = vectors @ vectors[:128].T
    costs = np.empty((128, len(_BETAS)), dtype=np.float64)
    for i, row in enumerate(cosine[:128]):
        other = group != group[i]
        best = np.array([row[other & (labels == k)].max() for k in range(8)])
        relative = best - best[labels[i]]
        for j, beta in enumerate(_BETAS):
            costs[i, j] = np.logaddexp.reduce(beta * relative)
    loss = costs.mean(axis=0)
    beta = next(
        b for b, value in zip(_BETAS, loss, strict=True) if value <= loss.min() + _TOL
    )

    gap = np.empty(128, dtype=np.float64)
    for i, row in enumerate(cosine[128:]):
        yes = profiles[:, choice[i]] == 1
        gap[i] = abs(row[yes].max() - row[~yes].max())
    return {"loss": loss, "beta": np.asarray(beta, dtype=np.float64), "gap": gap}
