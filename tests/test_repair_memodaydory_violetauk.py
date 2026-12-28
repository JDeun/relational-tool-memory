import unittest

import numpy as np
import rtm_repair_memodaydory_violetauk as r


class Control(unittest.TestCase):
    def test_no_clear(self):
        c = r.c.start(r.c.EMPTY)
        like = np.tile(np.arange(1, 36), (2, 1))
        p = {"eps": 0.15, "reset": 0.0}
        cur = r.advance("memory", c, like, like, p)
        np.testing.assert_allclose(cur[2], r.layer3.posterior(like, p))

    def test_flat(self):
        x = np.array([0.3, 0.4, 0.3])
        y = np.array([[0.5, 1.0, 1.5], [1.0, 1.0, 1.0]])
        np.testing.assert_allclose(r.world.shared(x, y)[0], x)
