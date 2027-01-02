import unittest

import numpy as np
import rtm_repair_memogap_score as s


class TestGapScore(unittest.TestCase):
    def test_expected(self):
        z = {
            "cause": np.ones((1, 64)),
            "rate": np.array([0.35]),
            "audit": s.p.schedule(),
            "reverse": np.zeros((1, 512, 64, 8), bool),
        }
        self.assertAlmostEqual(
            s.expected_oracle(z)[0], 0.75 + (17 * 0.4 + 15 * 0.16) / 128
        )
        z["cause"][:, 3] = 0
        with self.assertRaises(AssertionError):
            s.expected_oracle(z)

    def test_null(self):
        t = np.zeros((24, 512, 64, 2), np.int8)
        a = s.p.schedule()
        z = {
            "truth": t,
            "pick": np.repeat(t[:, :, :, None], 8, axis=3),
            "reverse": np.zeros((24, 512, 64, 8), bool),
            "belief": np.full((24, 512, 64, 6), 0.5),
            "age": s.p.age(a[:, 0]),
            "audit": a,
            "rate": np.full(24, 0.35),
            "cause": np.ones((24, 64), int),
            "switch": np.tile(np.repeat([64, 32, 25, 39], 2), 3),
        }
        x = {"vote": np.zeros((2, 4, 1024, 24), np.int8)}
        y = s.evaluate(x, z)
        self.assertFalse(y["passed"])
        np.testing.assert_array_equal(y["relations"], 1.0)
        np.testing.assert_array_equal(y["ci"], 0.0)
        np.testing.assert_array_equal(y["causes"], 0.5)
        z["reverse"][0, 0, 4, 0] = True
        with self.assertRaises(AssertionError):
            s.check(z)
