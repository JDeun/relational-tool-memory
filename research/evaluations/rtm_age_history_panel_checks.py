"""Target-free checks on the auxiliary cohort workflow."""

import unittest

import numpy as np
import rtm_age_history_panel_score as score


class Panel(unittest.TestCase):
    def test_duplicate(self):
        prep = score.prep
        x = prep.audit.evidence(np.ones(16))
        rates, ok = prep.dynamics(prep.audit.PRIOR, x, x)
        self.assertFalse(ok.any())
        np.testing.assert_allclose(rates, 0.5, rtol=0, atol=1e-12)

    def test_loss(self):
        p = np.full((121, 16, 64), 0.75)
        p[0] = 0.25
        y = np.zeros((16, 64))
        choices = {"uniform": np.full((120, 16), 1 / 16)}
        mask = np.ones((120, 2), bool)

        def run():
            return score.block(p, y, choices, mask)["uniform"]

        np.testing.assert_allclose(run(), [0.125, 0.125, 0.21875, 0.0625])
        mask[:] = False
        np.testing.assert_allclose(run(), [0.125, 0, 0.25, 0])

    def test_priors(self):
        prep = score.prep
        x = prep.audit.evidence(np.exp(np.linspace(-2, 4, 16)))
        r, hit = prep.dynamics(prep.audit.PRIOR, x, x[::-1])
        self.assertTrue(hit.all())
        expected = prep.study.rates(
            np.exp(np.linspace(-2, 4, 16)[np.r_[0:16, 15:-1:-1]]), 1 / 16
        )[16:]
        np.testing.assert_allclose(r[0], expected, rtol=0, atol=1e-12)
