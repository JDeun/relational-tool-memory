import unittest

import numpy as np
import rtm_repair_memodaydory_sandstoneowl as t


class Quota(unittest.TestCase):
    def test_actions(self):
        w = t.h.draw(np.random.default_rng(991016), 12)
        p = t.h.a.params()
        for i in range(10):
            f, a = [
                t.build(w, p, np.ones((8, 3)), i, enabled) for enabled in (False, True)
            ]
            np.testing.assert_array_equal(f == 0, a == 0)
            for v in (1, 2):
                self.assertTrue(((f == v).sum((1, 2)) == 8).all())
            self.assertTrue(((a > 0).sum((1, 2)) == 16).all())
