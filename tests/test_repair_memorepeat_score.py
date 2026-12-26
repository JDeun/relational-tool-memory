import unittest

import numpy as np
import rtm_repair_memorepeat_score as s


def sample():
    v = np.zeros((3, 32, 8, 2, 2, 3), np.int8)
    x = np.ones((3, 32, 8, 2, 2))
    x[..., 0, :] = 2
    return {
        "votes": v,
        "pick": s.p.choices(x),
        "strength": x,
        "rates": s.p.RATES,
        "methods": np.array(s.p.METHODS),
    }


class ValueTest(unittest.TestCase):
    def test_only_past_matters(self):
        z = sample()
        z["votes"][..., 0] = np.array([1, -1])[:, None]
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["expected"][:, 0, :, 0], 1)
        np.testing.assert_allclose(y["expected"][:, 1, :, 0], 0.9)
        np.testing.assert_allclose(y["expected"][0, 0, :, 6], 1 - s.p.RATES[:, 0])
        np.testing.assert_allclose(
            y["expected"][0, 2, :, 0], 0.95 - 0.5 * s.p.RATES[:, 0]
        )
        self.assertFalse(y["valid"].any())

    def test_same(self):
        z = sample()
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["expected"], 0.5)
        np.testing.assert_array_equal(y["adjusted"], 1)
        z["pick"][..., 1] = 0
        with self.assertRaises(ValueError):
            s.evaluate(z)

    def test_styles(self):
        d = np.ones((2, 16), np.int64)
        d[1, 8:] = -1
        np.testing.assert_array_equal(s.paired(d), [2 / 65536, 1])
