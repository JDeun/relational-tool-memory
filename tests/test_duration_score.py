import unittest

import numpy as np
from rtm_carry_online_budget_duration_reweight import accumulate

from research.runtime.rtm_duration_update import choices


class DurationTests(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[0.3, 0.7, 0.5], [0.2, 0.8, 0.5]])
        self.b = 1 - self.a
        self.f = np.array([0.9, 0.1, 0.3])

    def predict(self, w):
        return choices(self.f, self.a[0], np.zeros(3), self.a, self.b, w)

    def test_fixed(self):
        for i, k in ((0.0, 4), (0.5, 2), (1.0, 3)):
            y = self.predict(np.full_like(self.a, i))
            np.testing.assert_array_equal(y[0], y[k])
            np.testing.assert_array_equal(y[0], y[1])

    def test_new_reply(self):
        w = np.array([[0.0, 0.0, 0.5], [1.0, 1.0, 0.5]])
        v = self.predict(w)
        np.testing.assert_array_equal(v[0], [1.0, 0.0, 0.3])
        np.testing.assert_array_equal(v[1], self.f)
        np.testing.assert_allclose(v[7], self.b[1])
        w[1, 2] = 0.05
        np.testing.assert_array_equal(v[:, :2], self.predict(w)[:, :2])

    def test_bad_input(self):
        for w in (self.a[0], self.a * 3, self.a * np.nan):
            with self.assertRaises(ValueError):
                self.predict(w)

    def test_pre_reply_denominator(self):
        h, b, q = np.indices((128, 9, 2)).reshape(3, -1)
        w = np.full((128, 9), 1 / 18)
        masks = np.ones((6, 128, 64))
        gain = np.ones((8, len(h)))
        block, sums, counts = accumulate(w, (h, b, q), masks, gain)
        np.testing.assert_allclose(block, 2 / 64)
        np.testing.assert_allclose(sums / counts[:, None], 2 / 64)
