import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_changepoint as cp


class Change(unittest.TestCase):
    def test_blind(self):
        grid, joint = cp.population()
        out, delta, sym, r = cp.inspect(np.zeros((1, 2)), grid, joint)
        np.testing.assert_allclose(out[0, :, 0], 0.25, atol=1e-13, rtol=0)
        np.testing.assert_allclose(out[0, :, 1], out[0, :, 4], atol=1e-13, rtol=0)
        self.assertEqual(delta[0] + r + sym, 0.0)

    def test_evidence(self):
        grid, joint = cp.population()
        out, delta, sym, r = cp.inspect(cp.oracle()[None], grid, joint)
        self.assertGreater(delta[0], 0.5)
        self.assertEqual(r, 0)
        self.assertLess(sym, 1e-12)
        self.assertLess((cp.TIMING @ out[0])[0], 0.25)

    def test_invalid(self):
        for v in ([1, 2], [0, 0, np.nan], [[1, 2, 3, 4]]):
            with self.assertRaises(ValueError):
                cp.posterior(v)
