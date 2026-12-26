"""Enumerate all rule assignments, starts, and return times on short histories."""

import unittest

import numpy as np
import rtm_age_filter as age
import rtm_trust_library_joint as library


def enumerate_paths(first, prior, rows, ledger, error, h, joint):
    steps = len(rows)

    # One last atom represents a time beyond the observed horizon.
    def atoms(rates):
        survival = np.r_[1.0, np.cumprod(1 - rates)]
        return np.r_[survival[:-1] * rates, survival[-1]]

    out = np.zeros((steps, 4, 2))
    for i, start_mass in enumerate(atoms(h[0]), 1):
        if not joint:
            past = first.copy()
            for row in rows[:i]:
                past *= row[0].sum(1)
            detached = (past / past.sum()) @ prior
        for length, end_mass in enumerate(atoms(h[1]), 1):
            for cause in (1, 2):
                for a, pa in enumerate(first):
                    for b, pb in enumerate(prior[a] if joint else detached):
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


class LibraryJointChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(103501)
        self.rows = []
        for i in range(7):
            base = rng.dirichlet(np.ones(16), size=2)
            point = 1 + i % 3
            witness = i % 2
            obs = base * (((np.arange(16) >> point) & 1) == witness)
            self.rows.append((obs, base, point, witness))
        self.args = (
            np.array([0.8, 0.2]),
            np.array([[0.93, 0.07], [0.08, 0.92]]),
            self.rows,
        )
        self.h = age.schedule([1, 2, 3], [1, 2, 3], 3, 7)

    def test_full(self):
        records = {0: 0, 1: 1, 4: 0}
        for joint in (True, False):
            for h in self.h:
                ref = enumerate_paths(*self.args, records, 0.01, h, joint)
                actual = library.infer(*self.args, records, h[None], joint)
                np.testing.assert_allclose(ref, actual, rtol=0, atol=1e-12)
        self.assertGreater(
            abs(
                library.infer(*self.args, records, self.h[3:], True)
                - library.infer(*self.args, records, self.h[3:], False)
            ).max(),
            1e-6,
        )

    def test_restore(self):
        for joint in (True, False):

            def simulate(log, joint=joint):
                return library.infer(*self.args, log, self.h[3:], joint)

            records = {1: 1, 4: 1}
            initial = simulate(records)
            del records[4]
            altered = simulate(records)
            np.testing.assert_array_equal(initial[:4], altered[:4])
            self.assertGreater(abs(initial - altered).max(), 1e-6)
            records[4] = 1
            np.testing.assert_array_equal(initial, simulate(records))
            saved = self.rows[-1]
            self.rows[-1] = self.rows[0]
            np.testing.assert_array_equal(initial[:-1], simulate(records)[:-1])
            self.rows[-1] = saved

    def test_independent(self):
        p = np.array([0.35, 0.65])
        a, _, rows = self.args
        records = {3: 1}
        ref = age.filter_age(a, p, rows, records, 0.01, self.h[3:])[0]
        for joint in (True, False):
            actual = library.infer(
                a, np.tile(p, (2, 1)), rows, records, self.h[3:], joint
            )
            np.testing.assert_allclose(ref, actual, atol=1e-12, rtol=0)
