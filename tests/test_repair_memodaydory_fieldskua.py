import unittest

import numpy as np
import rtm_repair_memodaydory_fieldskua as f


class Filter(unittest.TestCase):
    def test_enum(self):
        h = np.zeros((1, 2, 4, 3))
        h[0, 0, 0, 0] = 1
        h[0, 1, 1, 1] = -1
        param = f.params()
        p, t, r = param
        current = f.forward(param, h)[0][0]
        brute = np.zeros_like(current)
        for k in range(3):
            for i in range(16):
                for j in range(16):
                    mass = (
                        p[i]
                        / 3
                        * (1 + r[0] * f.SIGN[i, 0])
                        * t[i, j]
                        * (1 - (k == 0) * r[1] * f.SIGN[j, 1])
                    )
                    brute[k] += mass * t[j]
        np.testing.assert_allclose(current, brute / brute.sum())

    def test_stream(self):
        rng = np.random.default_rng(989012)
        w = f.c.draw(rng, 32)
        h = f.m.evidence(f.c.record(w))
        param = f.fit(h)
        prev = f.forward(param, h[:, :3])[0]
        expected = f.forward(param, h)[0]
        np.testing.assert_allclose(f.forward(param, h[:, 3:], prev)[0], expected)
        np.testing.assert_allclose(f.forward(param, h * 0)[0].sum(2), 1 / 3)
