"""Check that rescaling past onset mass matches a full sequential replay."""

import unittest

import numpy as np
import rtm_age_filter as age
import rtm_age_prevalence as change


class PrevalenceChecks(unittest.TestCase):
    def test_replay(self):
        rng = np.random.default_rng(103801)
        rows = []
        for t in range(12):
            base = rng.dirichlet(np.ones(16), size=4)
            point = 1 + t % 3
            bit = t % 2
            obs = base * (((np.arange(16) >> point) & 1) == bit)
            rows.append((obs, base, point, bit))
        args = (
            rng.dirichlet(np.ones(4)),
            rng.dirichlet(np.ones(4)),
            rows,
            {2: 1, 4: 0, 8: 0},
            0.01,
        )
        h = age.schedule([1, 3, 5], [3, 4, 6], 2, len(rows))
        result = age.filter_age(*args, h)
        for i in range(len(h)):
            f = change.cumulative(h[i, 0])
            for chance in (0.0, 0.15, 0.83, 1.0):
                new = h[i : i + 1].copy()
                new[0, 0] = (
                    age.hazard(np.r_[chance * np.diff(f / f[-1]), 0.0])
                    if chance < 1
                    else np.r_[age.hazard(np.diff(f / f[-1])), 0.0]
                )
                ref = age.filter_age(*args, new)[0]
                np.testing.assert_allclose(
                    change.adjust(result[i], f, chance), ref, rtol=0, atol=1e-12
                )

    def test_no_evidence(self):
        f = np.array([0.0, 0.1, 0.15, 0.2])
        d = np.zeros((len(f), 4, 2))
        d[:, 0, 0] = 1 - f
        d[:, 2, 1] = f
        after = change.adjust(d, f, 0.5)
        np.testing.assert_allclose(after[:, 2, 1], 2.5 * f, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(d[0], after[0])
