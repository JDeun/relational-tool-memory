import unittest

import numpy as np
import rtm_repair_memoseparatecheck_policy as p


class Recheck(unittest.TestCase):
    def test_choice(self):
        m = np.zeros((2, 3, 64, 2, 2, 2, 17))
        m[..., 14] = -1
        m[..., 15] = 2
        coef = np.zeros(171)
        coef[0] = 1
        d = {"testKey": np.ones((64, 2, 2, 2, 2, 3, 19)), "profiles": p.src.TRUST}
        x = p.policy(d, {"margins": m, "coef": coef, "rates": p.RATES})
        a = x["choice"]
        self.assertEqual(a.shape, (2, 169, 64, 2, 2, 2, 5))
        np.testing.assert_array_equal(a[:, 0, ..., 0], 0)
        np.testing.assert_array_equal(a[:, 13, ..., 0], 1)
        np.testing.assert_array_equal(a[:, 26, ..., 0], 2)
        np.testing.assert_array_equal(a[..., 1], 1)
        np.testing.assert_array_equal(a[..., 3], 0)
        np.testing.assert_array_equal(a[..., 4], 2)
        np.testing.assert_array_equal(x["profile"][[0, 1, 2, 13, 26]], [1, 1, 2, 1, 0])

    def test_exact_ridge(self):
        rng = np.random.default_rng(7951)
        k = rng.normal(size=(64, 2, 2, 2, 2, 3, 19))
        coef = rng.normal(size=171)
        x = p.ridge_effect({"testKey": k}, coef)

        def read(key, profile):
            a = key[..., 0, :, :].reshape(-1, 57)
            return np.concatenate((a, *[a * (1 - 2 * e) for e in profile]), 1) @ coef

        for j, t in enumerate(p.src.TRUST):
            for i in range(2):
                partial = k.copy()
                partial[..., i, :] = 0
                np.testing.assert_allclose(
                    x[j, ..., i].ravel(), abs(read(k, t) - read(partial, t)), atol=1e-12
                )
        self.assertEqual(p.tickets(0, 1e-12), 1)
        with self.assertRaises(ValueError):
            p.tickets(np.nan, 1)
