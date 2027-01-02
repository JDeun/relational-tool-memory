import unittest

import numpy as np
import rtm_repair_memorevisealias_score as s


class Tests(unittest.TestCase):
    def test_conflict(self):
        v = np.zeros((2, 512, 15))
        v[..., 0] = np.tile([1, -1, -1, 1], 128)
        x = {"vote": v, "index": np.zeros(512, int), "overlap": np.ones(512, bool)}
        y = s.evaluate(x)
        np.testing.assert_array_equal(y["ceiling"], [256, 256, 0, 256, 0])
        np.testing.assert_array_equal(y["keep"], [True, False])
        v[..., 3] = v[..., 0]
        with self.assertRaises(ValueError):
            s.evaluate(x)

    def test_pure(self):
        v = np.zeros((2, 512, 15))
        y = s.evaluate(
            {"vote": v, "index": np.arange(512), "overlap": np.ones(512, bool)}
        )
        np.testing.assert_array_equal(y["totals"], [512, 512, 0, 0, 512])
        np.testing.assert_array_equal(y["keep"], False)
