import unittest

import numpy as np
import rtm_repair_memofactor_score as s


def sample():
    return {"vote": np.zeros((2, 4, 1024, 20), np.int8)}, [
        {
            "injectedTop": np.zeros((2, 24)),
            "injectedKL": np.zeros((2, 24)),
            "ordinaryFirst": np.zeros(24),
        }
        for _ in range(2)
    ]


class TestPrespec(unittest.TestCase):
    def test_success(self):
        z, r = sample()
        z["vote"][..., 13] = s.target()
        z["vote"][..., 0] = s.target()
        z["vote"][:, :, ::8, 0] = 0
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(y["p"], 2 / 65536)
        np.testing.assert_array_equal(y["adjusted"], 68 / 65536)
        self.assertTrue(y["superior"][:, 1].all())
        self.assertFalse(y["retain"][:, 0].any())
        np.testing.assert_array_equal(y["disagree"][:, 0], 0.25)
        self.assertTrue(y["preserved"].all())

    def test_interference(self):
        z, r = sample()
        r[0]["injectedTop"][0, :2] = 1
        r[1]["injectedKL"][1] = 0.03
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(y["preserved"], [[False, True], [True, False]])
        self.assertFalse(y["superior"].any())
        np.testing.assert_array_equal(y["adjusted"], 1.0)

    def test_leak(self):
        z, r = sample()
        z["vote"][..., 4] = s.target()
        with self.assertRaises(AssertionError):
            s.evaluate(z, r)

    def test_refit_tie(self):
        z, r = sample()
        for k in (0, 13):
            z["vote"][..., k] = s.target()
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(y["retain"], [[True, False]] * 2)
        np.testing.assert_array_equal(y["superior"], [[True, False]] * 2)
        np.testing.assert_array_equal(y["p"][:, -1], 1.0)
