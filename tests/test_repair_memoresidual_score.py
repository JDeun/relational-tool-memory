import unittest

import numpy as np
import rtm_repair_memoresidual_score as s


def sample():
    return {
        "vote": np.zeros((2, 4, 1024, 36), np.int8),
        "margins": np.zeros((2, 4, 1024, 36)),
    }, [
        {
            "gain": np.ones((4, 1024, 3)),
            "weightDifference": np.zeros((3, 1024, 2)),
            "injectedTop": np.zeros((3, 24)),
            "injectedKL": np.zeros((3, 24)),
            "ordinaryFirst": np.zeros(24),
            "timing": np.ones((20, 4)),
        }
        for _ in range(2)
    ]


class TestSymmetric(unittest.TestCase):
    def test_success(self):
        z, r = sample()
        z["vote"][..., 0] = s.prior.target()
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(y["adjusted"], 72 / 65536)
        self.assertTrue(y["superior"].all())
        self.assertTrue(y["preserved"].all())
        z["vote"][..., 10] = s.prior.target()
        y = s.evaluate(z, r)
        self.assertTrue(y["retain"].all())
        self.assertFalse(y["superior"].any())

    def test_interference(self):
        z, r = sample()
        r[0]["injectedTop"][2, :2] = 1
        r[1]["injectedKL"][1] = 0.03
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(
            y["preserved"], [[True, True, False], [True, False, True]]
        )
        self.assertFalse(y["superior"].any())
        np.testing.assert_array_equal(y["adjusted"], 1.0)

    def test_leak(self):
        z, r = sample()
        z["vote"][..., 5] = s.prior.target()
        with self.assertRaises(AssertionError):
            s.evaluate(z, r)

    def test_flips(self):
        z, r = sample()
        z["vote"][..., 0] = s.prior.target()
        z["vote"][:, :, ::8, 0] = 0
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(y["disagree"][:, 0], 0.25)
        self.assertFalse(y["retain"].any())

    def test_direct_subset(self):
        z, r = sample()
        z["vote"][..., 8] = s.prior.target()
        z["vote"][..., 17] = s.prior.target()
        np.testing.assert_array_equal(s.evaluate(z, r)["best"], 0.5)
        z["vote"][..., 19] = s.prior.target()
        np.testing.assert_array_equal(s.evaluate(z, r)["best"], 1.0)

    def test_context_family(self):
        z, r = sample()
        z["vote"][..., 0] = s.prior.target()
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(y["contextAdjusted"], 12 / 65536)
        z["vote"][..., 25] = s.prior.target()
        z["vote"][..., 18] = s.prior.target()
        y = s.evaluate(z, r)
        self.assertFalse(y["retain"].any())
        self.assertTrue(y["mimic"].all())

    def test_sensitivity(self):
        z, r = sample()
        r[0]["gain"][0, 0, 1] = 1.2
        z["vote"][:, 0, 0, 0] = 1
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(y["sensitivity"], [True, False])
        np.testing.assert_array_equal(y["changes"], 1)
        self.assertFalse(y["retain"].any())
