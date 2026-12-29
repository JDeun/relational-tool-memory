import unittest

import numpy as np
import rtm_repair_memodaydory_cypressdunlin as b


class TestPolicy(unittest.TestCase):
    def test_proof(self):
        self.assertEqual([b.proof(0.0), b.proof(0.5)], [0.0, 0.5])
        for r in b.RHO:
            self.assertAlmostEqual(b.prior(r).sum(), 1)

    def test_value(self):
        np.testing.assert_allclose(b.VALUE.sum((1, 2)), 1.0)
        for i, row in enumerate(b.STATES):
            self.assertAlmostEqual(
                b.terminal(np.eye(8)[i]), np.prod(np.where(row[:2], 0.8, 0.9))
            )

    def test_budget(self):
        for k in b.a.CASES:
            v = b.trial(160356200 + k, k, 64)
            self.assertLess(v["error"], 2e-12)

    def test_equivalent(self):
        for r in b.RHO:
            self.assertAlmostEqual(
                b.solve(r, 4, "memory")[0], b.solve(r, 4, "target")[0]
            )
