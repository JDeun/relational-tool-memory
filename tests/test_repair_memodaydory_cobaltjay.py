import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltjay as t


class Split(unittest.TestCase):
    def test_sampling(self):
        rng = np.random.default_rng(86106)
        data, ix, y = t.training(rng, 20)
        self.assertTrue((ix[:, 0] != ix[:, 1]).all())
        self.assertTrue((y.sum(1) <= 1).all())
        rates = t.histogram(data, ix, y)
        for p in t.fixed(data, t.raw(data), rates).values():
            np.testing.assert_allclose(p.sum((1, 2)), 1.0)

    def test_no_error(self):
        x, y = t.generate(np.random.default_rng(86107), t.ENV[0])
        self.assertEqual(y[0], 0)
        self.assertGreater(t.raw([x])[0, 0, y[1]], 0)
