import unittest

import numpy as np
import rtm_repair_memoaudit_score as s
from test_repair_memoaudit_policy import example


class AuditTest(unittest.TestCase):
    def test_probability(self):
        a = s.counts(1, 7)
        np.testing.assert_array_equal(s.counts(7, 1), a[[0, 2, 1]])
        np.testing.assert_array_equal(s.counts(0, 20), [0, 20**8, 0])

    def test_tie(self):
        x = example()
        x["paths"].fill(0)
        y = s.evaluate(x)
        np.testing.assert_array_equal(y["expected"], 0.5)
        np.testing.assert_array_equal(y["conflict"], 0.5)
        self.assertTrue(y["flat"].all())
        self.assertFalse(y["passed"].any())

    def test_better_source(self):
        x = example()
        v = x["paths"]
        v.fill(0)
        for a, b in np.ndindex(2, 2):
            v[..., a, b, 1, 0] = 1 - 2 * a
            v[..., a, b, 2, 0] = 1 - 2 * b
        y = s.evaluate(x)
        self.assertTrue(y["passed"].all())
        self.assertTrue((y["conflict"][:, 0, 0] > 0.5).all())
        self.assertTrue((y["conflict"][:, 1, 0] < 0.5).all())
        self.assertFalse(y["inRange"].any())

    def test_hidden(self):
        x = example()
        x["paths"].fill(0)
        x["paths"][..., 0, 4] = 1
        with self.assertRaises(ValueError):
            s.evaluate(x)
