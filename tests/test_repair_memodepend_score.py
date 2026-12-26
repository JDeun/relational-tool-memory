import unittest

import numpy as np
import rtm_repair_memodepend_policy as p
import rtm_repair_memodepend_score as s


def fixture():
    n, w = p.counts()
    return {
        "occurrences": n,
        "historyMass": w,
        "preferMismatch": p.decide(n),
        "mass": p.MASS.copy(),
    }


class TestCausal(unittest.TestCase):
    def test_cost(self):
        mass, calls = s.transitions(fixture())
        np.testing.assert_allclose(calls[1, 0], [1.25, 0, 1, 2, 1.25, 1.25, 1.25, 1.25])
        np.testing.assert_array_equal(mass[0, :, 1], p.MASS / 80)
        np.testing.assert_allclose(mass[:, :, 2, 0], 0.75)
        np.testing.assert_allclose(mass[:, :, 4, 0], 0.8125)
        self.assertTrue((mass[..., 7, 0] + 1.0e-12 >= mass[..., 0, 0]).all())

    def test_perfect(self):
        from rtm_repair_memojoin_score import signs

        vote = np.broadcast_to(signs().reshape(1, 32, 8, 4, 1), (2, 32, 8, 4, 14))
        y = s.evaluate({"vote": vote}, fixture())
        np.testing.assert_allclose(y["parity"], y["response"][..., 0, 0])
        np.testing.assert_allclose(y["restore"][0, 0, [1, 2]], [0.7, 0.75])
        np.testing.assert_allclose(y["parity"][0, 0, [1, 2]], [0.9, 0.75])
        self.assertGreater(y["restore"][0, 0, 5], y["restore"][0, 0, 6])
        self.assertLess(y["restore"][0, 1, 5], y["restore"][0, 1, 6])

    def test_stale(self):
        z = fixture()
        z["preferMismatch"][0] = 2
        with self.assertRaises(AssertionError):
            s.transitions(z)
