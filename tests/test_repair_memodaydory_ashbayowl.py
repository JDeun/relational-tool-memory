import unittest

import numpy as np
import rtm_repair_memodaydory_ashbayowl as g


class Compile(unittest.TestCase):
    def test_constant(self):
        p = np.ones((2, 4, 5))
        f = g.fuse(p, (np.ones((2, 4)), np.zeros((2, 4))))
        np.testing.assert_array_equal(f(np.arange(4)), 2)

    def test_shape(self):
        rng = np.random.default_rng(175556001)
        p = rng.random((2, 32, 5))
        line = rng.random((2, 2, 32))
        o = rng.random(32)
        np.testing.assert_allclose(
            g.fuse(p, line)(o), g.src.c.mix(p, g.src.apply(line, o))
        )

    def test_trial(self):
        model = g.src.c.fit(175556002)
        for k in range(8):
            g.src.trial(175556101 + k, k, model, 64, g.fuse)
