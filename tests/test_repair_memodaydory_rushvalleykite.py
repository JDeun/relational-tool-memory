import unittest

import numpy as np
import rtm_repair_memodaydory_rushvalleykite as g


class TestTransfer(unittest.TestCase):
    def test_odds(self):
        f = np.zeros((3, 14), int)
        a = np.zeros_like(f)
        a[0, 7:] = 1
        f[1] = 2
        f[2, 1:] = 2
        w = g.weights((f, a))
        self.assertAlmostEqual(
            w[0, 0] / w[0, 1], (0.8192 * 0.1808 / (0.248 * 0.752)) ** 7
        )
        self.assertEqual(w[1, 0], 0.5)
        self.assertAlmostEqual(w[2, 0] / w[2, 1], 0.8192 / 0.248)

    def test_joint(self):
        # With two disjoint deterministic outputs this isolates the task posterior.
        terms = np.tile(np.eye(4)[:2], (2, 1, 1))
        p = g.types(np.ones(2, int))
        odds = (0.8192 * 0.1808 / (0.248 * 0.752)) ** 7
        both, indiv, local, _ = g.read(
            terms,
            p,
            g.c.norm(np.array([[odds, 1.0]])),
            np.array([0]),
            np.array([1]),
            True,
        )
        self.assertEqual(both.tolist(), [1, 1])
        self.assertEqual(indiv.tolist(), [1, 0])
        self.assertEqual(local.tolist(), [1, 0])

    def test_no_transfer(self):
        model = g.q.fit(159656001)
        for k in g.c.CASES:
            row = g.trial(159656200 + k, k, model, 64)
            if k >= 6:
                self.assertEqual(row["scores"]["memory"], row["scores"]["ignore"])

    def test_missing(self):
        t = g.types(np.array([2, 2]))
        np.testing.assert_array_equal(t, 0.5)
