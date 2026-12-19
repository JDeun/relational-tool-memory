import unittest

import numpy as np
import rtm_trust_pool_transfer as transfer


class Transfer(unittest.TestCase):
    def test_limits(self):
        p = np.array([0.1, 0.5, 0.9])[:, None]
        s = np.array([-1000.0, 0.0, 1000.0])[None, :]
        for rho in (0.0, 0.5, 0.75, 1.0):
            q, gap = transfer.mix(s, p, rho)
            self.assertLess(gap, 1e-12)
            np.testing.assert_allclose(q[:, 1], (rho * p + (1 - rho) * (1 - p)).ravel())
            np.testing.assert_array_equal(q[:, 0], np.zeros(3))
            np.testing.assert_array_equal(q[:, -1], np.ones(3))
            np.testing.assert_allclose(q, transfer.mix(s, 1 - p, 1 - rho)[0])
        with self.assertRaises(AssertionError):
            transfer.mix(s, p, 1.01)

    def test_shared_evidence(self):
        p = np.array([0.2, 0.8])[:, None]
        s = np.array([[-2.0, 2.0]])
        q, _ = transfer.mix(s, p, 0.75)
        naive = 0.75 * transfer.weight(s, p) + 0.25 * transfer.weight(s, 1 - p)
        self.assertGreater(float(abs(q - naive).min()), 0.01)
