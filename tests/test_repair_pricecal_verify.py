import unittest

import numpy as np
import rtm_repair_pricecal_verify as v


class VerifyPrice(unittest.TestCase):
    def test_envelope(self):
        rng = np.random.default_rng(7221)
        for risk in rng.random((30, 5)):
            for budget in (0, 11, 16, 22, 32, 64):
                self.assertAlmostEqual(
                    v.budget_bound(risk, budget), v.score.frontier(risk, budget)
                )

    def test_paths(self):
        r = np.random.default_rng(7219)
        q = r.uniform(size=(4, 16))
        m = np.tile(
            v.p.old.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (1, 1, 1, 16),
        )
        f = v.p.paths(q, m, 0.32 * (1 - v.p.old.cal.GRID))
        idx = r.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        b = r.integers(-1, 2, (2, 4, 149, 128), dtype=np.int8)
        args = f, r.random(5), np.ones(2, bool)
        x = v.score.evaluate(idx, b, *args)
        v.compare(x, v.audit(idx, b, q, *args))
        f["calls"][0, 0, 0, 0, 0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            v.audit(idx, b, q, *args)
