import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance as cv


class TestConservation(unittest.TestCase):
    def setUp(self):
        self.data = {
            "ids": np.arange(60),
            "start": np.arange(60) * 3,
            "duration": 1 + np.arange(60) % 7,
            "pr": np.arange(60) % 2 == 1,
        }
        self.x = np.random.default_rng(5757).normal(size=(60, 16))
        self.y = np.arange(60) % 3
        self.hist = cv.history(self.data)
        self.prior = np.array([0.5, 0.2, 0.3])

    def test_equal_features(self):
        for v in (np.ones_like(self.x), np.zeros_like(self.x)):
            state = cv.memory(v, self.y, self.hist, self.prior)
            np.testing.assert_allclose(state["base"], state["prob"], atol=1e-13, rtol=0)

    def test_only_prior_receipts_and_repair(self):
        y = self.y.copy()
        y[25:] = (y[25:] + 1) % 3
        a = cv.memory(self.x, self.y, self.hist, self.prior)
        b = cv.memory(self.x, y, self.hist, self.prior)
        for key in a:
            np.testing.assert_array_equal(a[key][:26], b[key][:26])
        self.assertGreater(np.abs(a["prob"] - a["damaged"]).max(), 1e-4)
        np.testing.assert_allclose(a["prob"].sum(1), 1)

    def test_ineligible_history(self):
        self.hist[9, 0] = 9
        with self.assertRaises(ValueError):
            cv.memory(self.x, self.y, self.hist, self.prior)
