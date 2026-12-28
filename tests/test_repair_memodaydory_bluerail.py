import unittest

import numpy as np
import rtm_repair_memodaydory_bluerail as m


class Faults(unittest.TestCase):
    def test_perfect(self):
        h = m.density((1, 1, 1, 1))
        self.assertTrue(np.allclose(h[m.index(m.PHYSICAL)], np.eye(3) / 3))

    def test_silent(self):
        a = m.density((0, 0, 0, 0))
        p = m.post(a)
        y = m.grade(a, p, p)
        np.testing.assert_allclose(y, [2 / 3, 1 / 3, 0.25, 0, 0, 1])

    def test_codec(self):
        self.assertTrue(np.array_equal(m.index(m.OBS), np.arange(64)))
