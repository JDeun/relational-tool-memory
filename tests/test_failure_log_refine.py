"""R5819. Independently check refined interval decisions and the exact two-log cost."""

import unittest

import numpy as np
import rtm_failure_log_refine as refined
from test_failure_log_pool import _two_logs


class TestRefinement(unittest.TestCase):
    def test_strict_brackets(self):
        cost = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
        lo = np.array([0.1, 0.11, 0.09, 0.08, 0.09])
        hi = np.array([0.11, 0.12, 0.1, 0.09, 0.11])
        np.testing.assert_array_equal(refined.decide(lo, hi, cost), [-1, 1, -1, 0, -1])
        with self.assertRaises(ValueError):
            refined.decide(hi, lo, cost)

    def test_from_archived_grid(self):
        data = refined.pool.single.task.load(
            refined.DEST,
            "ec4c8d00558a245b0cd71342b9cdb7097c9a4eb6321cf7793b7bff711ee1fba3",
        )
        q = np.array(refined.pool.single.Q)
        cols = np.rint(q * 3000).astype(int)
        np.testing.assert_allclose(data["grid"][cols], q, atol=1e-14, rtol=0)
        lo = data["lower"][:, cols].T
        hi = data["upper"][:, cols].T
        known = refined.pool.single.risk(0, 0)
        paid = known + 0.04 / np.arange(1, 65)
        exact = _two_logs()
        self.assertLessEqual(lo[2, 1], exact)
        self.assertGreaterEqual(hi[2, 1], exact)
        self.assertTrue(np.all((hi < paid) | (lo > paid)))
        np.testing.assert_array_equal(data["decision"], lo > paid)
        np.testing.assert_array_equal(
            np.flatnonzero(data["decision"][2]) + 1, np.arange(7, 26)
        )
        self.assertEqual(int(data["decision"].sum()), 19)
