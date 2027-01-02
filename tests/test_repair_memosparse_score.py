import unittest

import numpy as np
import rtm_repair_memosparse_score as s


class TestRateGroups(unittest.TestCase):
    def test_balance(self):
        a = s.p.schedule()
        z = {
            "truth": np.zeros((48, 512, 64, 2), np.int8),
            "pick": np.zeros((48, 512, 64, 8, 2), np.int8),
            "reverse": np.zeros((48, 512, 64, 8), bool),
            "belief": np.full((48, 512, 64, 7), 0.5),
            "age": s.p.gap.age(a[:, 0]),
            "audit": a,
            "rate": np.repeat(s.p.RATES, 8),
            "cause": np.ones((48, 64), int),
            "switch": np.tile(np.repeat([64, 32, 25, 39], 2), 6),
        }
        x = {"vote": np.zeros((2, 4, 1024, 24), np.int8)}
        y = s.evaluate(x, z)
        self.assertFalse(y["passed"].any())
        np.testing.assert_array_equal(y["relations"], 1)
        np.testing.assert_array_equal(y["answer"], 0.5)
        np.testing.assert_array_equal(y["ci"], 0)
        z["reverse"][0, 0, 6, 0] = True
        with self.assertRaises(AssertionError):
            s.check(z)

    def test_budget(self):
        with self.assertRaises(ValueError):
            s.check({"truth": np.zeros(1)})
