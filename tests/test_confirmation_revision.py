import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_revision as f


class TestReview(unittest.TestCase):
    def test_select(self):
        x = np.arange(6)
        ix = (x, x, x)
        obs = (ix, x, x, x[:, None], x, x)
        a = f.select(obs, np.stack(ix)[:, [3, 5]])
        np.testing.assert_array_equal(a[1], [3, 5])
        with self.assertRaises(AssertionError):
            f.select(obs, np.array([[0], [1], [0]]))

    def test_future(self):
        h = np.zeros(4, int)
        k = np.arange(4)
        x = np.zeros((4, 43))
        x[0, 1] = 1
        x[1, 2] = 1
        x[2:, 3] = 1
        x[:, 8] = 0.5
        obs = ((h, h, k), None, None, x, np.zeros(4), np.ones(4))
        doc = {s: np.ones((1, 1, 1, 4)) for s in ("two", "ab", "ba")}
        index = np.array([0, 8]).reshape(2, 1, 1, 1)
        start = f.prepare(doc, 0, obs, index)
        np.testing.assert_array_equal(start[2], [0, 0, 8, 8])
        index[1] = 500
        changed = f.prepare(doc, 0, obs, index)
        for a, b in zip(start, changed, strict=True):
            np.testing.assert_array_equal(a[:2], b[:2])
