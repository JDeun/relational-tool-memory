import unittest

import numpy as np
import rtm_repair_memorecent_score as s


def fixture():
    h, w = s.p.histories()
    return {
        "history": h,
        "historyMass": w,
        "preferMismatch": s.p.decide(h),
        "mass": s.p.MASS,
    }


class TestDrift(unittest.TestCase):
    def test_bounds(self):
        z = fixture()
        m, c, r = s.transitions(z)
        np.testing.assert_allclose(c, 1.25)
        np.testing.assert_allclose(m[:, :, 5, 0], 0.8125)
        np.testing.assert_allclose(m[:, 0, 8, 0], 0.925)
        np.testing.assert_allclose(m[:, 1, 8, 0], 0.825)
        np.testing.assert_allclose(m[..., 3], 0.0)
        np.testing.assert_allclose(r[0, :, 1], r[2, :, 1])
        np.testing.assert_allclose(r[:, 0, 2], r[0, :, 2])

    def test_perfect(self):
        x = np.zeros((2, 64, 8, 4, 17), np.int8)
        x[..., 0] = np.array(
            [
                [1 - 2 * (a ^ b ^ l ^ r) for a, b in np.ndindex(2, 2)]
                for _, l, r in np.ndindex(2, 2, 2)
            ]
        )
        y = s.evaluate({"vote": x}, fixture())
        np.testing.assert_allclose(y["restore"], y["response"][..., 0, 0])
        np.testing.assert_allclose(y["response"][..., 1:], 0.5)
        np.testing.assert_allclose(y["metric"][..., 0, 0], y["total"])

    def test_mutation(self):
        z = fixture()
        z["preferMismatch"][0, 0, 0] = -1
        with self.assertRaises(AssertionError):
            s.transitions(z)
