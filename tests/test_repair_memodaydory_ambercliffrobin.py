import unittest

import numpy as np
import rtm_repair_memodaydory_ambercliffrobin as x


class TestDecision(unittest.TestCase):
    def test_jensen(self):
        grid = x.utility.GRID
        curve = np.maximum(grid, 1 - grid)
        modes = np.array([0.5, -0.1])
        corr = np.array([0.05, -0.15])
        p = np.array([[(1 + 0.16 * modes + 0.76 * i * corr) / 2] * 2 for i in (1, -1)])
        cond, avg, joint, inf = x.summarize(
            np.array([0.5, 0.5]), np.full((2, 2), 0.5), p, curve
        )
        np.testing.assert_allclose(cond, [[0.559, 0.565], [0.521, 0.549]])
        np.testing.assert_allclose(avg, [0.562, 0.535])
        np.testing.assert_allclose(joint, [0.503, 0.535])
        self.assertAlmostEqual(inf, avg.max())

    def test_joint(self):
        seed = 258166001
        counts, curves, widths = x.d.fit(seed)

        def check(s, l, c, t, b, p):
            if len(l) < 23:
                ref = (
                    x.d.expected(s, False, l, c, t, b, p)[:2]
                    - x.g.value(t, x.u.mode(s), p)[:2]
                )
                np.testing.assert_allclose(
                    ref, x.scores(s, l, c, t, b)[2][2], atol=2e-12, rtol=0
                )
            return x.decide(s, l, c, t, b, "main")

        for k in [1, 6]:
            _, stats = x.collect(seed, 4, k, counts, curves, check)
            self.assertEqual(sum(d["live"] for d in stats), 23)
        self.assertEqual(
            x.validate(seed, 4, counts, curves, widths)["diag"]["revision"], 3
        )
