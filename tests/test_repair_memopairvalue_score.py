import unittest

import numpy as np
import rtm_repair_memopairvalue_score as s


def data():
    t = np.zeros((1, 2, 4, 2), np.int8)
    a = np.zeros((1, 2, 2), np.int8)
    vals = zip(*(s.p.compare(x, y) for x, y in zip(a, t, strict=True)), strict=True)
    return dict(
        zip(["pick", "double", "observed", "values"], map(np.stack, vals), strict=True),
        truth=t,
    )


class TestBudget(unittest.TestCase):
    def test_unbought(self):
        z = data()
        s.check(z)
        z["observed"][0, 0, 1, 3, 0] = 0
        with self.assertRaises(AssertionError):
            s.check(z)

    def test_lookahead(self):
        z = data()
        z["values"][0, 0, 0] = [1, 0] if z["double"][0, 0, 0, 0] else [0, 1]
        with self.assertRaises(AssertionError):
            s.check(z)

    def test_parity(self):
        z = data()
        z["truth"][0, 0, 1] = 1
        z["observed"][0, 0, 1, 3] = -1
        with self.assertRaises(AssertionError):
            s.check(z)
