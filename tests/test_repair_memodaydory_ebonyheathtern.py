import unittest

import numpy as np
import rtm_repair_memodaydory_ebonyheathtern as s


class Skip(unittest.TestCase):
    def test_permission(self):
        i = np.arange(3)
        np.testing.assert_array_equal(
            s.decide(i, np.array([0, 0, 0]), np.array([2, 1, 1])), [0, 0, 1]
        )

    def test_empty(self):
        _, _, _, x = s.e.observe(s.job(171356001, 1, 64))
        out, e = s.resolve(x, None, np.zeros(128), [], None, None)
        np.testing.assert_array_equal(out, s.g.general(x.x))
        self.assertEqual(e, 0)

    def test_subset(self):
        model = s.c.fit(171356101)
        for k in range(8):
            v = s.trial(171356111 + k, k, model, 96)
            self.assertTrue(0 < v["info"]["work"][0] < 192)
