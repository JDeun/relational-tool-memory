import unittest

import numpy as np
import rtm_repair_memodaydory_marshplainfalcon as z


class TestAdvance(unittest.TestCase):
    def test_weights(self):
        np.testing.assert_allclose(z.soft(np.full(3, -10000.0)), 1 / 3)

    def test_all(self):
        model = z.b.fit(165756001)
        for k in z.a.CASES:
            item = z.trial(165756100 + k, k, model, 128)
            self.assertLess(item["error"], 2.0e-12)
            self.assertLessEqual(abs(item["params"][2]), 1.0)

    def test_matching(self):
        model = z.b.fit(165756002)
        a = z.calibrate(165756003, 0, model)
        b = z.calibrate(165756003, 6, model)
        np.testing.assert_array_equal(a[2], b[2])
