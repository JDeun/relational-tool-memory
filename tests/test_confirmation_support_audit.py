import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_support_audit as m


class Likelihood(unittest.TestCase):
    def test_ratio(self):
        raw = np.log(np.array([[1.0, 1.0], [3.0, 1.0], [2.0, 2.0], [3.0, 5.0]]))
        first = np.ones((2, 2), bool)
        second = np.eye(2, dtype=bool)
        p, q, e = m.direct(raw + 1000, np.full((2, 2), 0.5), first, second)
        np.testing.assert_allclose(q, [0.5, 0.5])
        np.testing.assert_allclose(p[:, 0], [0.5, 0.75, 0.5, 0.375])
        self.assertLess(e, 1e-12)
        with self.assertRaises(ValueError):
            m.direct(raw, first, first, ~first)

    def test_selection(self):
        steps = np.zeros((256, 8), int)
        steps[:, 5] = 61
        steps[31::32, 5] = 5
        np.testing.assert_array_equal(m.select(steps), np.r_[0, 31:256:32])
        steps[:, 5] = 61
        np.testing.assert_array_equal(m.select(steps), np.arange(0, 256, 32))
