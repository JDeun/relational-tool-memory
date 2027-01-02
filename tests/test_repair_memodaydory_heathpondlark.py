import unittest

import numpy as np
import rtm_repair_memodaydory_heathpondlark as w


class TestInterval(unittest.TestCase):
    def test_convexity(self):
        st = np.arange(1, 37, dtype=float).reshape(3, 3, 2, 2)
        st /= st.sum()
        cv = np.maximum(w.GRID, 1.0 - w.GRID)
        channel = np.array([[0.8, 0.2], [0.2, 0.8]])
        for n in (2, 4, 16, 19):
            signs = [1] * n
            base, top = w.c.triple(w.y.first(st, signs, channel), signs)
            for e in [
                np.linspace(0.02, 0.5, 16),
                np.repeat([0.05, 0.15, 0.25, 0.45], 4),
            ]:
                bank = np.eye(2)[None] * (1 - 2 * e[:, None, None]) + e[:, None, None]
                bank[::3] = bank[::3, ::-1].copy()
                lo, hi, exact = [w.weighted(base, top, cv, d) for d in w.bounds(bank)]
                self.assertTrue(
                    np.all(exact >= lo - 1e-12) and np.all(exact <= hi + 1e-12)
                )
                np.testing.assert_allclose(
                    exact, w.c.tree(base, top, bank, cv)[0], atol=1e-12, rtol=0
                )

    def test_data(self):
        seed = 260766001
        params = w.fit(seed)
        row = w.x.compare(seed, 7, *params, w.ARMS, w.decide, "full")
        self.assertEqual(row["diag"]["live"], 21)
        self.assertEqual(row["scores"]["same"], row["scores"]["full"])
