import unittest

import numpy as np
import rtm_repair_memodaydory_hazelcliffswift as x


class TestMapping(unittest.TestCase):
    def test_shift(self):
        for j, p in enumerate(x.PERM):
            np.testing.assert_array_equal(np.sort(p), np.arange(42))
            np.testing.assert_array_equal(x.PERM[-j][p], np.arange(42))

    def test_prior(self):
        i, p = x.hypotheses((3, np.array([1, 4])))
        self.assertEqual(i.shape, (48, 4))
        self.assertAlmostEqual(p.sum(), 0.8)

    def test_mixture(self):
        s = 210356001
        w = x.core.a.c.fit(s + 50)
        for k in (0, 1, 4, 7):
            row = x.trial(s + 100 * k, k, w, x.core.sensor.learn(s), 64)
            self.assertEqual(len(row["info"]["unseen"]), 44)
            self.assertLessEqual(abs(sum(row["info"]["movement"][4:9]) - 1000000), 3)
