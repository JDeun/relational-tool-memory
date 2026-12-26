"""Compare the extra signed-bit likelihood with direct enumeration of latent paths."""

import unittest
from itertools import product

import numpy as np
import rtm_age_condition as study


def enumerate_paths(args, tick, bit, error):
    first, prior, rows, ledger, h = args
    n = len(rows)

    def event(rates):
        survival = np.r_[1.0, np.cumprod(1 - rates)]
        return np.r_[survival[:-1] * rates, survival[-1]]

    onset, length = map(event, h[0])
    untrusted = [(None, 1 - len(ledger) * study.full.RATE)] + [
        (k, study.full.RATE) for k in ledger
    ]
    law = np.zeros((n, 2))
    masks = np.arange(16)
    for i, d, cause, a, b, (bad, mass) in product(
        range(n + 1),
        range(n + 1),
        (1, 2),
        range(len(first)),
        range(len(prior)),
        untrusted,
    ):
        weight = onset[i] * length[d] * 0.5 * first[a] * prior[b] * mass
        if not weight:
            continue
        for t, (table, base, point, _) in enumerate(rows):
            active = i < t <= i + 1 + d
            obs = table[b if active else a].copy()
            if active and cause == 2:
                obs = obs.sum() * base[a]
            value = (masks >> point) & 1
            if t in ledger and ledger[t] is not None:
                obs *= 0.5 if t == bad else np.where(value == ledger[t], 0.99, 0.01)
            if t == tick:
                obs *= np.where(value == bit, 1 - error, error)
            law[t] += weight * obs.reshape(-1, 2).sum(0)
            weight *= obs.sum()
    return law[:, 1] / law.sum(1)


class SignedConditionTests(unittest.TestCase):
    def test_outcome_and_phase_enumeration(self):
        rng = np.random.default_rng(108001)
        rows = []
        for i in range(5):
            base = rng.dirichlet(np.ones(16), size=2)
            pt = 1 + i % 3
            r = i % 2
            rows.append((base * (((np.arange(16) >> pt) & 1) == r), base, pt, r))
        h = study.full.source.age.schedule([1, 2], [1, 2], 2, 5)[3:]
        for value, omit, error in product((0, 1), (False, True), (0.001, 0.5)):
            ledger = {0: 0, 2: 1, 3: 1}
            args = (np.array([0.1, 0.9]), np.array([0.6, 0.4]), rows, ledger, h)
            out = study.update(args, 2, value, error, omit)
            self.assertEqual(ledger[2], 1)
            if omit:
                ledger[2] = None
            ref = enumerate_paths(args, 2, value, error)
            np.testing.assert_allclose(out, ref, atol=1e-12, rtol=0)
