import unittest

import numpy as np
import rtm_repair_memorevisit_policy as p


class InputTest(unittest.TestCase):
    def test_tie(self):
        a = np.zeros((32, 2, 2))
        x, y, w = p.decisions(a)
        np.testing.assert_array_equal(x[..., 0], 1)
        np.testing.assert_array_equal(y[..., 0], 1)
        np.testing.assert_array_equal(y[..., 1], 2)
        self.assertFalse(w.any())
        a[:, 0] = 1
        x, y, w = p.decisions(a)
        np.testing.assert_array_equal(x[..., 0], 2)
        np.testing.assert_array_equal(y, 3)
        np.testing.assert_array_equal(w, 1)

    def test_observability(self):
        a = np.random.default_rng(7605).normal(size=(32, 2, 2))
        old = p.decisions(a)
        a[0, 1, 0] = 9.0
        for b, c in zip(old, p.decisions(a), strict=True):
            np.testing.assert_array_equal(b[:, :, :, 1], c[:, :, :, 1])
