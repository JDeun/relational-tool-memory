import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaydory_bushchough as t


class Exact(unittest.TestCase):
    def test_enumerate(self):
        params = t.initialize()
        p, a, e = params
        k = np.arange(8).reshape(1, 2, 4)
        prob = np.zeros(16)
        for i, j in product(range(16), repeat=2):
            v = p[i] * a[i, j]
            for bit, cat in zip(np.r_[t.BITS[i], t.BITS[j]], k.ravel(), strict=True):
                v *= e[bit, cat // 5, cat % 5]
            prob += v * a[j]
        np.testing.assert_allclose(prob / prob.sum(), t.forward(params, k)[2][0])
        new = t.improve(params, k)
        for x in new:
            np.testing.assert_allclose(x.sum(-1), 1)

    def test_effective_prob(self):
        k = np.arange(8).reshape(1, 2, 4)
        p, a, e = t.initialize()
        new = t.improve((p, a, e), k)
        np.testing.assert_allclose(new[1].sum(0), 1)
