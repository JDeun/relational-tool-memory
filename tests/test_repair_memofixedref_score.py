import unittest

import numpy as np
import rtm_repair_memofixedref_score as s


def sample():
    return {"vote": np.zeros((2, 4, 1024, 2, 8), np.int8)}, {
        "vote": np.zeros((2, 4, 1024, 37), np.int8)
    }


class TestSides(unittest.TestCase):
    def test_error(self):
        z, r = sample()
        z["vote"][..., 0] = s.labels()
        z["vote"][..., 1] = -s.labels()
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(y["overall"][0, 0], [1, 1, 0, 1])
        np.testing.assert_array_equal(y["overall"][0, 1], [0, 0, 1, 1])
        self.assertTrue(y["superior"].all())

    def test_ties(self):
        z, r = sample()
        y = s.evaluate(z, r)
        np.testing.assert_array_equal(y["overall"][0, 0], [0.5, 0.25, 0.25, 0.5])
        self.assertFalse(y["keep"].any())
        np.testing.assert_array_equal(y["adjusted"], 1)
