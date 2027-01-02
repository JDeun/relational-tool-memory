"""R9038. Learn conditional joint response frequencies without a hidden regime label."""

import numpy as np
import rtm_repair_memodaytwincause_data as data


def fit(d, actions, y, b):
    n = len(d)
    if (
        d.shape != (n, 8)
        or actions.shape != (n, 2)
        or y.shape != (2, n, 2)
        or b.shape != (2, n, 8)
    ):
        raise ValueError("Invalid learning examples")
    i = np.arange(n)
    query = d[i[:, None], actions]
    rest = np.ones_like(d, dtype=bool)
    rest[i[:, None], actions] = False
    # Combined key for the two observed conflicts and the two returned bits.
    codes = 8 * query[:, 0] + 4 * query[:, 1] + 2 * y[:, :, 0] + y[:, :, 1]
    key = codes.ravel()
    outcomes = 1 + np.bincount(key, minlength=16).reshape(2, 2, 2, 2)
    totals = np.zeros((16, 4), np.int64)
    positives = np.zeros_like(totals)
    roles = np.where(d == 0, 2, 3)
    roles[i, actions[:, 0]] = 0
    roles[i, actions[:, 1]] = 1
    joint = (4 * codes[:, :, None] + roles).ravel()
    totals[:] = np.bincount(joint, minlength=64).reshape(16, 4)
    positives[:] = np.bincount(joint[b.ravel() == 1], minlength=64).reshape(16, 4)
    if not np.all(totals > 0):
        raise ValueError("Missing support for conditional table")
    # Keep the selected groups' posteriors, remove transfers to other groups.
    baseline = []
    for v in range(2):
        mask = rest & (d == v)
        baseline.append((1 + b[:, mask].sum()) / (2 + 2 * mask.sum()))
    return {
        "likelihood": outcomes / outcomes.sum(axis=(2, 3), keepdims=True),
        "posterior": ((1 + positives) / (2 + totals)).reshape(2, 2, 2, 2, 4),
        "count": totals,
        "positive": positives,
        "own": np.array(baseline),
    }


def report():
    obs = data.read(9037)
    b = obs["truth"] ^ obs["report"]
    if not (b == b[..., :1]).all():
        raise ValueError("Nonuniform training outcome")
    return {
        "run": 9038,
        "registration": data.REG,
        "sources": [data.PINS[9037]],
        "layout": "Probabilities indexed by D of two chosen groups and two SQL control responses. Last index: each chosen address, unchanged unqueried and conflicting unqueried.",
    }, fit(
        data.diff(obs["old"], obs["report"]), obs["actions"], obs["checked"], b[..., 0]
    )


if __name__ == "__main__":
    data.io.save(data.file(9038, "fit"), *report())
