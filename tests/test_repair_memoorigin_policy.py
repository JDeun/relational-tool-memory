import unittest

import numpy as np
from rtm_repair_memoorigin_policy import acquire, env, sample


class Sample(unittest.TestCase):
    def test_keys(self):
        table = np.zeros((1536, 8), np.int64)
        for i in range(4):
            table[512 + 4 * i : 1024 : 16, 5::2] = [i // 2, i % 2]
        x, exact = sample(table, 45)
        shared, latent, _, errors, changes = env(45)
        self.assertTrue((latent[shared == 1] == latent[shared == 1, :1]).all())
        np.testing.assert_array_equal(exact, changes)
        np.testing.assert_array_equal(x["obs"], changes ^ errors[..., 4:])
        self.assertEqual(set(x), {"flag", "errors", "current", "obs"})
        with self.assertRaises(ValueError):
            acquire(x, exact, lambda *a: a[-1](np.ones((1024, 8, 6), int) * 2))

        def twice(*a):
            a[-1](np.ones((1024, 8, 6), int))
            a[-1](np.ones((1024, 8, 6), int))

        with self.assertRaises(ValueError):
            acquire(x, exact, twice)
