import unittest

import numpy as np
from rtm_repair_memodaynoise_math import verify_interval, verify_rates
from rtm_repair_memodaynoise_policy import masks
from rtm_repair_memodaynoise_score import rates, thresholds
from rtm_repair_memodaynoise_verify import reselect


class TestNoise(unittest.TestCase):
    def test_protection(self):
        x = np.ones((2, 3, 8, 512))
        x[:, :, 7, 3::8] = -1
        actual = masks(x)
        a, b = reselect(x)
        np.testing.assert_array_equal(a, actual["ask"])
        np.testing.assert_array_equal(b, actual["accept"])
        self.assertEqual(b[0, 0, 0].sum(), 64)
        self.assertEqual(a[0, 0, 0].sum(), 128)
        self.assertFalse(b[0, 0, 0, 0])
        self.assertTrue(b[0, 0, 0, 3])

    def test_mixture(self):
        rng = np.random.default_rng(5)
        p = rng.permutation(512)
        target = rng.integers(0, 2, size=(512, 32))
        good = np.broadcast_to(target[p], (2, 3, 8, 512, 32)).copy()
        bad = good.copy()
        bad[:, :, :6] = 1 - bad[:, :, :6]
        good[:, :, -2:, :, ::2] = 1 - good[:, :, -2:, :, ::2]
        bad[:, :, -2:] = good[:, :, -2:]
        r = rates(good, bad, p, target)
        np.testing.assert_allclose(r["bySeed"], verify_rates(good, bad, p, target))
        np.testing.assert_allclose(r["interval"], verify_interval(good, bad, p, target))
        self.assertEqual(r["rate"][0, 2, 1, 0], 0.75**2)
        self.assertEqual(r["rate"][0, 2, 0, 0], 0.75)
        for t in thresholds(r["bySeed"]):
            self.assertTrue((t == 0.5).all())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            thresholds(np.zeros((2, 3, 5, 3, 8)))
        with self.assertRaises(ValueError):
            masks(np.zeros((2, 3, 3, 512)))
