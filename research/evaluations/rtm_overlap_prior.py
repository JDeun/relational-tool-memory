"""Separated experimental schedule and direct estimators trained on observations."""

import numpy as np


def support(tag):
    splits = {"train": {0, 1, 4, 7}, "A": {2, 6}, "B": {3, 5}}
    return [i for i in range(64) if (i % 8 - i // 8) % 8 in splits[tag]]


def components(old, step):
    """Columns: uniform mass per cell, then seven single-event masses."""
    prior = np.zeros((64, 8), dtype=float)
    prior[:, 0] = 1
    l, r = divmod(old, 8)
    x, y = (7 if k == 7 else (k + step) % 7 for k in (l, r))
    for j, (i, k) in enumerate(
        ((l, r), (7, r), (l, 7), (x, r), (l, y), (x, y), (7, 7)), 1
    ):
        prior[8 * i + k, j] = 1
    return prior


def schedule(tag):
    """Only data generation and the privileged upper bound see these frequencies."""
    coefs = (
        [1, 128, 64, 64, 64, 64, 64, 0]
        if tag != "B"
        else [1, 32, 144, 144, 32, 32, 16, 48]
    )
    return {
        i: (components(i, 2 if tag == "A" else 1) @ coefs).astype(int).tolist()
        for i in support(tag)
    }


def signature(values):
    if len(values) != 7 or any(x not in (0, 1) for x in values) or sum(values) > 1:
        raise ValueError("invalid archived responses")
    return list(values).index(1) if sum(values) else 7


def bind(names, events):
    index = {name: [] for name in names}
    if len(index) != 2:
        raise ValueError("expected two names")
    for name, act, bit in events:
        index[name].append((act, bit))
    states = []
    for name in names:
        ordered = sorted(index[name])
        if [i for i, _ in ordered] != list(range(7)):
            raise ValueError("incomplete archive")
        states.append(signature([b for _, b in ordered]))
    return 8 * states[0] + states[1]


def recover(record, names, offset=0):
    events = [(names[i // 7], i % 7, b) for i, b in enumerate(record["hits"])]
    return bind(names, (events[offset:] + events[:offset])[::-1])


def empirical(catalog):
    # Infer both old and new response classes from real diagnostic traces.
    codes = [recover(row, ("L", "R")) for row in catalog]
    if sorted(codes) != list(range(64)):
        raise ValueError("ambiguous catalog")
    counts = {}
    for old, mass in schedule("train").items():
        observed = np.zeros(64)
        for code, w in zip(codes, mass, strict=True):
            observed[code] += w
        counts[codes[old]] = observed
    return counts


class Direct:
    def __init__(self, counts):
        y = np.concatenate(list(counts.values()))
        candidates = []
        for step in range(1, 7):
            design = np.vstack([components(k, step) for k in counts])
            w = np.linalg.lstsq(design, y, rcond=None)[0].clip(min=0)
            candidates.append((float(np.square(design @ w - y).sum()), step, w))
        error, self.step, w = min(candidates, key=lambda row: row[:2])
        self.coef = np.round(w, decimals=9)
        self.fit = {
            "step": self.step,
            "coefficients": self.coef.tolist(),
            "squared_error": round(error, 8),
        }
        self.transition = np.zeros((8, 8))
        for key, p in counts.items():
            x, y = divmod(key, 8)
            self.transition[x] += p.reshape(8, 8).sum(1)
            self.transition[y] += p.reshape(8, 8).sum(0)

    def prior(self, key, method):
        if method == "program":
            return components(key, self.step) @ self.coef
        if method == "marginal":
            l, r = divmod(key, 8)
            return np.outer(self.transition[l], self.transition[r]).ravel()
        if method == "uniform":
            return np.ones(64)
        if method == "stale":
            return np.ones(64) + 448 * (np.arange(64) == key)
        raise ValueError("unknown estimate")
