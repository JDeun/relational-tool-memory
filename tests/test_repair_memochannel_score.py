import unittest

import numpy as np
import rtm_repair_memochannel_score as s


class TestReadout(unittest.TestCase):
    def setUp(self):
        self.v = np.broadcast_to(s.target()[None, ..., None], (2, 4, 1024, 20)).copy()
        self.w = self.v[..., :5].copy()

    def test_identity(self):
        y = s.evaluate({"vote": self.w}, {"vote": self.v})
        np.testing.assert_array_equal(y["keep"], True)
        np.testing.assert_array_equal(y["agreement"], 1.0)

    def test_partial(self):
        self.w[1, ..., 0] = 0
        y = s.evaluate({"vote": self.w}, {"vote": self.v})
        np.testing.assert_array_equal(y["damage"][:, 0], [0, 0.5])
        np.testing.assert_array_equal(y["keep"], [0, 1, 1, 1, 1])

    def test_invalid(self):
        self.v[1, 1, 1, 15] = 2
        with self.assertRaises(ValueError):
            s.evaluate({"vote": self.w}, {"vote": self.v})
