import unittest

import numpy as np
import rtm_repair_memophase_score as s


class TestScore(unittest.TestCase):
    def test_balance(self):
        rng = np.random.default_rng(52)
        v = np.zeros((2, 4, 1024, 24), np.int8)
        start = rng.integers(0, 2, (12, 512, 2), dtype=np.int8)
        truth = np.repeat(start[:, :, None], 64, axis=2)
        audit = s.p.schedule()
        z = {
            "start": start,
            "truth": truth,
            "audit": audit,
            "pick": np.repeat(truth[:, :, :, None], 6, axis=3),
            "cause": np.zeros((12, 64), int),
            "belief": np.full((12, 512, 64, 5), 0.5),
            "reverse": np.zeros((12, 512, 64, 6), bool),
        }
        y = s.evaluate({"vote": v}, z)
        np.testing.assert_array_equal(y["causes"], 0.5)
        np.testing.assert_array_equal(y["relations"], 1)
        np.testing.assert_array_equal(y["answer"], 0.5)
        self.assertFalse(y["passed"])
        z["pick"][0, 0, 0, 0, 1] ^= 1
        with self.assertRaises(AssertionError):
            s.check(z)

    def test_shape(self):
        with self.assertRaises(ValueError):
            s.check({"truth": np.empty(0), "audit": s.p.schedule()})
