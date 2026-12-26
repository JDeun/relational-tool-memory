import unittest

import numpy as np
import rtm_repair_freshtrust_score as s
from rtm_repair_freshtrust_counts import totals


class Contrast(unittest.TestCase):
    def test_reselect(self):
        rng = np.random.default_rng(7136)
        x = rng.integers(-1, 2, (2, 47, 128), dtype=np.int8)
        x[1, 6:18] = x[0, 6:18]
        x[1, 32] = x[0, 32]
        index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        ok = np.array([True, False])
        expected = totals(x, index, ok)
        for k, value in s.evaluate(x, index, ok).items():
            np.testing.assert_array_equal(value, expected[k])
        x[0, 32] = 1
        x[1, 32] = -1
        with self.assertRaises(ValueError):
            s.evaluate(x, index, ok)
