"""Enumerate all rule assignments, starts, and return times on short histories."""

import unittest

import numpy as np
import rtm_age_filter as age


def enumerate_paths(first, prior, rows, ledger, error, h):
    steps = len(rows)

    # One last atom represents a time beyond the observed horizon.
    def atoms(rates):
        survival = np.r_[1.0, np.cumprod(1 - rates)]
        return np.r_[survival[:-1] * rates, survival[-1]]

    out = np.zeros((steps, 4, 2))
    for i, start_mass in enumerate(atoms(h[0]), 1):
        for length, end_mass in enumerate(atoms(h[1]), 1):
            for cause in (1, 2):
                for a, pa in enumerate(first):
                    for b, pb in enumerate(prior):
                        path = 0.5 * start_mass * end_mass * pa * pb
                        for t, (table, base, point, witness) in enumerate(rows):
                            phase = 0 if t < i else cause if t < i + length else 3
                            likelihood = table[b if phase in (1, 2) else a].copy()
                            if phase == 2:
                                likelihood = likelihood.sum() * base[a]
                            if t in ledger:
                                match = (
                                    (np.arange(len(likelihood)) >> point) & 1
                                ) == ledger[t]
                                likelihood *= np.where(match, 1 - error, error)
                            out[t, phase] += path * likelihood.reshape(-1, 2).sum(0)
                            path *= likelihood.sum()
    return out / out.sum((1, 2), keepdims=True)


class AgeFilterChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(103501)
        self.rows = []
        for i in range(7):
            base = rng.dirichlet(np.ones(16), size=2)
            point = 1 + i % 3
            witness = i % 2
            obs = base * (((np.arange(16) >> point) & 1) == witness)
            self.rows.append((obs, base, point, witness))
        self.args = (np.array([0.8, 0.2]), np.array([0.35, 0.65]), self.rows)
        self.h = age.schedule([1, 2, 3], [1, 2, 3], 3, 7)

    def test_all_paths(self):
        ledger = {0: 0, 1: 0, 5: 1}
        got = age.filter_age(*self.args, ledger, 0.01, self.h)
        for k, h in enumerate(self.h):
            ref = enumerate_paths(*self.args, ledger, 0.01, h)
            np.testing.assert_allclose(got[k], ref, atol=1e-12, rtol=0)

    def test_no_future(self):
        x = age.filter_age(*self.args, {1: 1, 5: 0}, 0.01, self.h)
        y = age.filter_age(*self.args, {1: 1, 5: 1}, 0.01, self.h)
        np.testing.assert_array_equal(x[:, :5], y[:, :5])
        self.assertGreater(np.max(abs(x[:, 5:] - y[:, 5:])), 1e-4)

    def test_legacy_survival(self):
        a, d = age.baseline(64)
        np.testing.assert_allclose(
            np.cumprod(1 - age.hazard(a)),
            0.75 + 0.25 * (31 / 32) ** np.arange(1, 65),
            rtol=0,
            atol=1e-14,
        )
        self.assertEqual(np.count_nonzero(d[:3]), 0)
        self.assertAlmostEqual(d[3], 0.25**4)
        self.assertTrue(np.all(np.diff(age.hazard(d)) >= 0))

    def test_restore_and_zero_emission(self):
        self.rows[1][0][0] = 0
        x = age.filter_age(*self.args, {}, 0.01, self.h)
        self.assertFalse(x[0, :5, 3].any())
        self.assertTrue(x[0, 5:, 3].sum() > 0)
        self.assertTrue(np.isfinite(x).all())
