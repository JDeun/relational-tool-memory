import unittest

import numpy as np
import rtm_repair_memodaydory_tuftedchough as t


class Test(unittest.TestCase):
    def test_condition(self):
        d, key = t.panel(np.random.default_rng(88111), 2, 16)
        b = t.extra(d, key[0])
        self.assertTrue((b[0] != b[2][:, None]).all())
        np.testing.assert_array_equal(t.solve(d, "old"), t.solve(b, "old"))
        p = t.solve(d, "static")
        np.testing.assert_array_equal(p[:, 1:3], 0)

    def test_filter(self):
        import itertools

        x = np.zeros((1, 22), int)
        y = x.copy()
        y[0, 18:21] = 1
        p = t.solve((x, y, np.ones(1, int)))
        z = np.zeros(4)
        for r, e in t.CASES:
            for rule in t.RULE:
                a = rule[0]
                prior = (e if a else 1 - e) ** 16
                for path in itertools.product((0, 1), repeat=7):
                    v = prior * (0.25 if path[0] else 0.75)
                    for j in range(6):
                        v *= e if a ^ path[j] ^ int(y[0, 16 + j]) else 1 - e
                        v *= r if path[j] != path[j + 1] else 1 - r
                    z[2 * (path[5] ^ rule[1]) + (path[6] ^ rule[1])] += v
        np.testing.assert_allclose(p[0], z / z.sum())
