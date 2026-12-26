"""R9534. Optimize paired excess hits over hard and monotone shared selectors."""

import numpy as np
import rtm_repair_memodaygradecap_paths as m
import rtm_repair_memodaygradegate_measure as ledger


def masses(index, truth, ticks):
    labels = 2 * m.e.focus.labels(index).reshape(16, 16, 2) - 1
    if ticks.shape != truth.shape or not np.isin(ticks, np.arange(9)).all():
        raise ValueError("Bad history or tick shape")
    out = np.zeros((16, 16, 9), np.int64)
    for site in range(32):
        counts = np.zeros((2, 9), np.int64)
        np.add.at(counts, ((truth[..., site] < 0).astype(int), ticks[..., site]), 1)
        out[site % 16] += labels[site % 16] @ counts
    return out.reshape(-1, 9)


def table(base, edge, n, mass):
    # Each sign transition adds or subtracts a signed truth count. At q=0
    # the two routes agree. Column n is a sentinel for no transition.
    events = np.zeros((len(base), n + 1), np.int64)
    sign = np.where(base[:, None] > 0, -1, 1)
    for k in (0, 1):
        np.add.at(
            events, (np.arange(len(base))[:, None], edge[k]), (1 - 2 * k) * sign * mass
        )
    return np.cumsum(events[:, :n], axis=1)


def optimum(scores, margin):
    if not np.isfinite(margin).all() or len(margin) != len(scores):
        raise ValueError("Incompatible margins")
    levels, group = np.unique(margin, return_inverse=True)
    n = scores.shape[1]
    rows = np.zeros((len(levels), n), np.int64)
    np.add.at(rows, group, scores)
    # Enumerate one change from always closed to always open, including endpoints.
    gains = rows[:, 0] - rows[:, -1]
    cut = int(np.argmax(np.r_[0, np.cumsum(gains)]))
    hard = np.where(group < cut, 0, n - 1)
    # For each possible current weight, retain the best previous no larger one.
    back = np.empty(rows.shape, np.int32)
    best = rows[0]
    for i, row in enumerate(rows[1:], 1):
        prefix = np.maximum.accumulate(best)
        back[i] = np.maximum.accumulate(np.where(prefix == best, np.arange(n), 0))
        best = prefix + row
    path = np.empty(len(rows), np.int32)
    path[-1] = np.argmax(best)
    for i in range(len(rows) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    choice = np.stack([hard, path[group], scores.argmax(1)])
    value = scores[np.arange(len(scores)), choice].sum(-1)
    if not (value[1] == best.max() and (np.diff(value) >= 0).all()):
        raise ArithmeticError("Inconsistent calibration bound")
    return value, choice


def report():
    data = m.read(9533)
    index = m.e.read(9518)["index"]
    mass = np.stack(
        [
            masses(
                index, m.e.read(9519)["truth"], m.e.read(9524)["tick"][0, 0, :, :, 1]
            ),
            masses(
                index, ledger.read(9528)["truth"], ledger.read(9531)["tick"][:, :, 1, 0]
            ),
        ]
    )
    numerator = np.empty((2, 2, 3), np.int64)
    choice = np.empty((2, 2, 3, 256), np.int32)
    for i, j in np.ndindex(2, 2):
        counts = table(
            data["a"][i], data["edge"][i], len(data["qg"[i] + "_grid"]), mass[j]
        )
        numerator[i, j], choice[i, j] = optimum(counts, data["margin"][i])
    return {
        "run": 9534,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9518, 9519, 9524, 9528, 9531, 9533)],
        "layout": "Oracle upper bound on internal minus direct z, not held-out performance. Model, independent DP / conflict ledger, one threshold / nondecreasing / unrestricted per item. Divide excess counts by 1024 for a 512-answer mean. Choice stores a witness grid index per item.",
    }, {
        "mass": mass,
        "numerator": numerator,
        "upper": numerator / 1024,
        "choice": choice,
        "excluded": numerator[:, :, 1] < 8 * 1024,
    }


if __name__ == "__main__":
    m.io.save(m.file(9534, "score"), *report())
