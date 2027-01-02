"""R1728. Exact information in previous corrections when switch time is hidden."""

import json
from itertools import product

import numpy as np

LOW, HIGH = 0.01, 0.25


def histories(n):
    assert 0 <= n < 8
    # A switch at 8 indexes the static half. Both initial conditions are possible.
    t = np.arange(8)
    h = np.array(list(product((0, 1), repeat=n)), int)
    a, b = np.array([LOW, HIGH]), np.array([HIGH, LOW])
    rates = np.where(
        t[None, None, :] < np.arange(1, 9)[:, None, None],
        a[None, :, None],
        b[None, :, None],
    )
    prior = np.array([1 / 14] * 7 + [0.5])[:, None, None] / 2
    prob = (
        np.prod(
            np.where(
                h[None, None, :, :], rates[:, :, None, :n], 1 - rates[:, :, None, :n]
            ),
            axis=-1,
        )
        * prior
    )
    assert abs(prob.sum() - 1) < 1e-12
    truth = rates[:, :, n, None]
    w = prob.sum((0, 1))
    m = (prob * truth).sum((0, 1))

    def pool(groups):
        return (np.bincount(groups, m) / np.bincount(groups, w))[groups]

    # All prefixes have positive probability under both static hypotheses.
    stationary = prob[-1]
    estimates = {
        "ordered": m / w,
        "count": pool(h.sum(-1)),
        "last": pool(h[:, -1] if n else np.zeros(1, int)),
        "fixed": np.full(len(w), 0.13),
        "stationary": (stationary * truth[-1]).sum(0) / stationary.sum(0),
        "disclosed": (prob * truth).sum(1, keepdims=True) / prob.sum(1, keepdims=True),
    }
    assert abs(m.sum() - 0.13) < 1e-12
    return h, prob, truth, estimates


def metrics(n):
    _, prob, truth, estimates = histories(n)
    irreducible = float((prob * truth * (1 - truth)).sum())
    rows = {}
    for k, p in estimates.items():
        mse = float((prob * (p - truth) ** 2).sum())
        brier = float((prob * (truth * (1 - p) ** 2 + (1 - truth) * p**2)).sum())
        assert abs(brier - irreducible - mse) < 1e-13
        rows[k] = {"rateMSE": mse, "nextBrier": brier}
        if k != "disclosed":
            diff = (prob * (p - estimates["ordered"]) ** 2).sum()
            assert abs(diff - (mse - rows["ordered"]["rateMSE"])) < 1e-13
    assert rows["disclosed"]["rateMSE"] <= rows["ordered"]["rateMSE"] + 1e-14
    return rows


def report():
    steps = [metrics(k) for k in range(8)]
    means = {
        k: {metric: float(np.mean([s[k][metric] for s in steps])) for metric in row}
        for k, row in steps[0].items()
    }
    return {
        "run": 1728,
        "equalCheckWeights": means,
        "perCheck": steps,
        "prefixes": 255,
        "countMinusOrdered": means["count"]["nextBrier"]
        - means["ordered"]["nextBrier"],
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
