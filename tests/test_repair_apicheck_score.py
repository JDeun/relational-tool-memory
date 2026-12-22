import unittest

import numpy as np
import rtm_repair_apicheck_score as s


class Execution(unittest.TestCase):
    def setUp(self):
        self.z = s.p.assign()
        self.y = np.zeros((2, 2, 16, 32), int)
        self.z.update(votes=self.y, low=self.y == 1, high=self.y == 1)
        self.z["low"][..., :8] = True
        self.z["high"][..., 24:] = True
        self.route = np.array(list(np.ndindex(40, 2, 2, 2)))
        self.calls = np.tile(["q", "r", "a", "b"], (32, 1))
        self.rates = np.array([1, 0.5])

    def run_checks(self):
        return s.evaluate(self.z, self.route, self.calls, self.rates)

    def test_tie(self):
        z = self.run_checks()
        np.testing.assert_allclose(z["mean"][0, 0], [0.5, 0.625, 0.625, 0.625, 0.625])
        np.testing.assert_allclose(z["noisy"][1], 0.5)

    def test_wrong_count(self):
        self.z["high"][0, 0, 0, 0] = True
        with self.assertRaises(ValueError):
            self.run_checks()

    def test_same(self):
        self.calls[1, 3] = "a"
        with self.assertRaises(ValueError):
            self.run_checks()

    def test_remedy(self):
        self.y[:] = 1 - 2 * (self.z["key"] ^ self.route[64::2][self.z["event"]][..., 2])
        self.y[..., :8] *= -1
        z = self.run_checks()
        np.testing.assert_allclose(z["mean"][0, 0], [0.75, 1.0, 0.75, 0.8125, 1.0])
        self.assertFalse(z["internal"].any())
