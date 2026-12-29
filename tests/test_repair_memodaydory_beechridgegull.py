import unittest

import numpy as np
import rtm_repair_memodaydory_beechridgegull as d


class Public(unittest.TestCase):
    def test_gate(self):
        v = np.array([0, 1])
        np.testing.assert_array_equal(
            d.gate(v, np.array([0, 0]), np.array([1, 2])), [0, 2]
        )

    def test_masks(self):
        v = np.zeros(4, int)
        masks = d.decompose(np.array([0, 1, 1, 0]), np.array([1, 0, 2, 0]), v)
        np.testing.assert_array_equal(masks, np.eye(4, dtype=bool)[:3])

    def test_trial(self):
        t = d.j.c.fit(174956001)
        p = d.j.calibrate(174956001, t, 64)
        for k in range(8):
            d.trial(174956101 + k, k, t, p, 48)
