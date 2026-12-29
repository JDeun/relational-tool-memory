import unittest

import numpy as np
import rtm_repair_memodaydory_fernwatertern as r


class Learning(unittest.TestCase):
    def test_gradient(self):
        _, (pre, post, err) = r.train(166356001)
        self.assertLess(post, pre)
        self.assertLess(err, 1e-6)

    def test_paths(self):
        w = r.a.draw(166356002, 4, 6)
        e = r.experts(w.obs)
        for k in range(3):
            np.testing.assert_array_equal(
                r.choose(w.obs, np.tile(np.eye(3)[k], (12, 1))), e[:, k]
            )

    def test_read(self):
        for k in r.a.a.CASES:
            r.trial(166356101 + k, k, r.initial(166356010), 10)
