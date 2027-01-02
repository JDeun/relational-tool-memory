import unittest

import numpy as np
import rtm_repair_memodaydory_petrelstar as t


class Utility(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(t.pool(np.ones((2, 3)) * 0.5, np.array([0.1, 0.9])).sum(), 0)

    def test_exact(self):
        p = np.array([[0.8, 0.15, 0.05], [0.1, 0.7, 0.2]])
        f = np.array([0.4, 0.6])
        b = t.w.normalize(np.array([7, 8, 5, 1, 2, 7], dtype=float))
        values = []
        for action in range(3):
            total = 0.0
            for ret in (0, 1):
                w = b * t.w.factor(p, 0, action, ret)
                v = t.w.predict(p, t.w.normalize(w))
                total += w.sum() * (np.maximum(v, 1 - v).mean(1) @ f)
            values.append(total)
        self.assertAlmostEqual(
            max(values), values[t.decide(b, p[0], t.pool(p, f), "utility")]
        )
