"""Compare one retained health signal with an independently enumerated short world."""

import unittest
from itertools import product

import numpy as np
import rtm_age_fault_single as trial


def exact(args, at, answer, error):
    first, prior, rows, ledger, h = args

    def law(rates):
        survival = np.r_[1, np.cumprod(1 - rates)]
        return np.r_[survival[:-1] * rates, survival[-1]]

    onset, duration = map(law, h[0])
    rate = trial.study.full.RATE
    places = [(None, 1 - rate * len(ledger)), *((i, rate) for i in ledger)]
    result = np.zeros((len(rows), 2))
    for i, d, f, a, b, (bad, p) in product(
        range(len(onset)),
        range(len(duration)),
        (0, 1),
        range(len(first)),
        range(len(prior)),
        places,
    ):
        w = onset[i] * duration[d] * first[a] * prior[b] * 0.5 * p
        for j, (obs, base, point, _) in enumerate(rows):
            active = i < j <= i + 1 + d
            x = obs[b if active else a].copy()
            fault = active and f
            if fault:
                x = x.sum() * base[a]
            if j in ledger:
                x *= (
                    0.5
                    if bad == j
                    else np.where(
                        ((np.arange(16) >> point) & 1) == ledger[j], 0.99, 0.01
                    )
                )
            if j == at:
                w *= 1 - error if fault == answer else error
            result[j] += w * x.reshape(-1, 2).sum(0)
            w *= x.sum()
    return result[:, 1] / result.sum(1)


class SingleObservationTests(unittest.TestCase):
    def test_held_signal(self):
        rng = np.random.default_rng(109701)
        rows = []
        for j in range(5):
            x = rng.dirichlet(np.ones(16), size=2)
            point = 1 + j % 3
            rows.append(
                (x * (((np.arange(16) >> point) & 1) == j % 2), x, point, j % 2)
            )
        h = trial.study.full.age.schedule([1, 2], [1, 2], 2, 5)[3:]
        args = (np.array([0.3, 0.7]), np.array([0.4, 0.6]), rows, {0: 1, 2: 0, 3: 1}, h)
        z = trial.paths(args, 2)
        for e in (0, 0.05, 0.5):
            pred, _, _ = trial.prior.sensor(z, np.zeros(5, bool), e)
            for answer in (0, 1):
                np.testing.assert_allclose(
                    pred[answer], exact(args, 2, answer, e), atol=1e-12, rtol=0
                )
