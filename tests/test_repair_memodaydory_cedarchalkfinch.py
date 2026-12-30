import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaydory_cedarchalkfinch as x


class TestContraction(unittest.TestCase):
    def test_projection(self):
        chan = np.array([[0.72, 0.13], [0.28, 0.87]])
        state = np.arange(1, 37, dtype=float).reshape(3, 3, 2, 2)
        state /= state.sum()
        for n in (0, 3, 4, 5, 14, 15, 16, 17, 18, 19):
            signs = [i % 2 for i in range(n)]
            for projected in (False, True):
                p = x.reduce(state, signs, chan, 3, projected)
                for bit, y in product(range(2), repeat=2):
                    first = x.u.step(state, chan[y], signs + [bit])
                    if projected:
                        first = first.sum(3, keepdims=True) * x.u.mode(first)
                    for k in range(3):
                        vals = []
                        for seq in product((0, 1), repeat=k):
                            cur = first
                            path = signs + [bit]
                            for v in seq:
                                path.append(v)
                                cur = x.u.step(cur, np.ones(2), path)
                            vals.append(x.u.mode(cur)[1])
                        self.assertAlmostEqual(
                            float(np.mean(vals)), p[k, bit, y], places=12
                        )

    def test_live(self):
        seed = 258966001
        params = x.h.d.fit(seed)
        for k in (1, 7):
            row = x.validate(seed, k, *params)
            self.assertEqual(row["diag"]["horizon"], 66)
            self.assertEqual(row["scores"]["analytic"][3], 0)
