import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaydory_beryltern as b


class Bivariate(unittest.TestCase):
    def test_grid(self):
        w = b.d.draw(np.random.default_rng(79195001), 10, "novel")
        param = b.a.params()
        s = b.f.track(b.d.prefix(w), param)
        i, j = b.select(s, param)
        with self.assertRaises(ValueError):
            b.prepare(s, param, i, i)
        data = b.prepare(s, param, i, j)
        for u, v in product((-1, 0, 1), repeat=2):
            z = np.zeros((len(s), 4, 3))
            for ids, y in ((i, u), (j, v)):
                z[np.arange(len(s)), ids // 2, 1 + ids % 2] = y
            post = b.f.assimilate(s, z, b.f.law(param, 7)[0]) @ param[1]
            ref = b.f.read(post, param)
            np.testing.assert_allclose(
                b.read(data, np.full(len(s), u), np.full(len(s), v)), ref, atol=1e-11
            )
