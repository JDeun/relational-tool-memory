import unittest

import numpy as np
import rtm_repair_memorefitted_score as s


class MatchedTest(unittest.TestCase):
    def setUp(self):
        self.v = np.zeros((3, 4, 1024, 3), np.int8)
        self.ref = {"vote": np.zeros((2, 4, 1024, 36), np.int8)}

    def test_positive(self):
        self.v[1:, :, :, 0] = s.target()
        y = s.evaluate({"vote": self.v}, self.ref)
        self.assertTrue(y["retain"].all())
        np.testing.assert_array_equal(y["adjusted"][:, 0], 12 / 65536)
        np.testing.assert_array_equal(y["rawDelta"], 0)

    def test_language(self):
        self.v[1:, :, :, 0] = s.target()
        self.v[1:, :, s.p.src.ROWS[:, 1] == 1, 0] = 0
        y = s.evaluate({"vote": self.v}, self.ref)
        self.assertFalse(y["retain"].any())
        np.testing.assert_array_equal(y["gain"][:, 0], 0.25)

    def test_broken(self):
        self.v[1, 0, 0, 0] = -2
        with self.assertRaises(ValueError):
            s.evaluate({"vote": self.v}, self.ref)
