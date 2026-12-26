import unittest

import numpy as np
import rtm_repair_memocaution_policy as p


class TestCaution(unittest.TestCase):
    def test_schedule(self):
        rates, c, a, b = p.simulate()
        self.assertEqual(a.shape, (21, 256, 2))
        self.assertEqual(b.shape, (21, 256, 64, 2))
        np.testing.assert_array_equal(rates, np.repeat([0.1, 0.2, 0.35], 7))
        np.testing.assert_allclose(c[6], 0.055)
        with self.assertRaises(ValueError):
            p.regime(0.6)

    def test_same_as_previous(self):
        a = np.array([[1, 0], [0, 0]], np.int8)
        b = np.array([[1, 1, 0, 0], [0, 1, 0, 1]], np.int8)
        old = p.drift.predictions(a, b, np.ones(4, int))[0]
        v, pr = p.decide(a, b)
        np.testing.assert_array_equal(v[:, :, 1:3], old[:, :, [0, 2]])
        for i, q in enumerate(p.CUTS):
            np.testing.assert_array_equal(
                (v[:, :, i] != v[:, :, 2]).any(-1), pr > q + 1e-12
            )
        b[:, 3] ^= 1
        np.testing.assert_array_equal(v[:, :3], p.decide(a, b)[0][:, :3])
