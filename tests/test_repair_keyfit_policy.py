import unittest

import numpy as np
import rtm_repair_keyfit_policy as m


class Fold(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6824)
        self.old = rng.normal(size=(96, 3, 7))
        self.q = rng.normal(size=self.old.shape)
        i = np.arange(48)
        self.f = i // 8
        self.language = i // 4 % 2
        self.index = (i // 4 * 4)[:, None] + np.arange(4)
        self.p = rng.random(48)

    def fit(self):
        return m.fit(self.f, self.language, self.index, self.old, self.q, self.p)

    def test_held_tool_is_excluded_from_learning(self):
        a = self.fit()
        self.p[:8] = 1 - self.p[:8]
        b = self.fit()
        np.testing.assert_array_equal(a[:8], b[:8])
        self.assertGreater(abs(a[8:] - b[8:]).max(), 0.001)

    def test_other_queries_cannot_affect_one(self):
        a = self.fit()
        self.q[2:] *= -1
        np.testing.assert_array_equal(a[0], self.fit()[0])

    def test_constant_reward_has_no_signal(self):
        self.p[:] = 0.25
        np.testing.assert_array_equal(self.fit(), np.zeros((48, 2)))
        self.index[0, 1] = 9
        with self.assertRaises(AssertionError):
            self.fit()
