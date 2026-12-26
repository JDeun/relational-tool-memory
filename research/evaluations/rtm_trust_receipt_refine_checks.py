"""Verify sparse elimination with a full scan for every new bound."""

import unittest

import numpy as np
import rtm_trust_receipt_refine as r


class TestRefine(unittest.TestCase):
    def test_sparse(self):
        rng = np.random.default_rng(1528)
        x = rng.integers(-6, 7, size=(3, 12)).astype(float)
        z = np.stack([x, -x], 1)
        grid = r.a.grids(z)

        def proof(c):
            return c, rng.integers(-90, 90, size=(z.size, 6))

        p = proof(r.CUT - 1200)
        pending, discarded = r.initial(z, grid, [p])
        exact = np.array(list(r.a.rows(z, grid, *p)))
        self.assertGreaterEqual(exact.max(), r.CUT)
        self.assertLess(exact.min(), r.CUT)
        for value in (r.CUT - 1300, 0):
            p = proof(value)
            if not pending:
                break
            discarded = r.update(z, grid, *p, pending, discarded)
            exact = np.minimum(exact, np.array(list(r.a.rows(z, grid, *p))))
            summary = r.summarize(pending, discarded)
            self.assertEqual(summary["unresolved"], int((exact >= r.CUT).sum()))
            if summary["unresolved"]:
                want = np.unravel_index(exact.argmax(), exact.shape)
                self.assertEqual(summary["indices"], list(want))
            else:
                self.assertIsNone(summary["indices"])
            self.assertGreaterEqual(
                int(summary["upper"]["numerator"]), int(exact.max())
            )
        self.assertFalse(pending)
