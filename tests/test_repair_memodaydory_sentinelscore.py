"""Synthetic checks for the sealed source/answer crossing."""

import unittest

import numpy as np
import rtm_repair_memodaydory_sentinelscore as scoring


class ScoreTest(unittest.TestCase):
    def test_crossing_with_ties(self):
        rng = np.random.default_rng(17)
        yes = rng.integers(2, size=(8, 4, 2)).astype(bool)
        margin = rng.integers(-1, 2, size=(3, 8, 4, 2)).astype(float)
        hits = np.array([0, 16, 30, 32])
        out, slope = scoring.join(hits, margin, yes)
        for i in range(3):
            for j, h in enumerate(hits):
                count = 0
                for k in range(32):
                    for row, col, side in np.ndindex(8, 4, 2):
                        pred = margin[i, row, col, side ^ int(k >= h)] > 0
                        count += int(pred == yes[row, col, side])
                self.assertEqual(out[i, j], count / 64)
            self.assertEqual(slope[i], (out[i, -1] - out[i, 0]) / 32)
        margin[0, 0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            scoring.join(hits, margin, yes)

    def test_paired_gates_and_independent_bootstrap(self):
        n = 11
        p = np.ones((n, 3, 2, 4, 5, 32), np.int8)
        p[..., 2, :] = -1
        bank = {
            "old": np.ones((n, 32), np.int8),
            "truth": -np.ones((n, 2, 32), np.int8),
            "pred": p,
            "ns": np.full((*p.shape[:-1], 2), 4000, np.int64),
        }

        def evaluate():
            out = scoring.evaluate(
                bank, np.ones((1, 8, 4, 2)), np.zeros((8, 4, 2), bool)
            )
            self.assertTrue(scoring.audit_bootstrap(bank, out)["reproduced"])
            return out

        out = evaluate()
        self.assertTrue(out["conditional"])
        self.assertTrue(out["unconditional"])
        self.assertEqual(out["timingHalfStale"]["wallQuantilesUs"], [[4.0] * 3] * 5)
        p[:, 1, :, :, 1, :] = -1
        self.assertFalse(evaluate()["conditional"])
        p[:, 1, :, :, 1, :] = 1
        p[:, 0, :, :, 1, :] = -1
        p[0, 0, :, :, 2, :] = 1
        self.assertFalse(evaluate()["conditional"])
        p[0, 0, :, :, 2, :] = -1
        bank["truth"][:, :, 0] = 1
        p[..., 2, 0] = 1
        p[..., 4, 0] = -1
        self.assertTrue(evaluate()["conditional"])
        self.assertFalse(evaluate()["unconditional"])
        p[1, 2, 0, 3, 0, 0] = -1
        with self.assertRaises(AssertionError):
            evaluate()

    def test_no_pseudoreplication(self):
        g = np.zeros((3, 10, 3))
        g[0] = np.arange(10)[:, None]
        g[1] = g[0] + 2
        g[2] = 10 - g[0]
        ci, lower = scoring.intervals(g)
        for i in (1, 2):
            np.testing.assert_array_equal(lower[i], lower[0])
        np.testing.assert_allclose(ci[0] + 2, ci[1])
        self.assertLess(lower[0, 1], ci[0, 0, 1])


if __name__ == "__main__":
    unittest.main()
