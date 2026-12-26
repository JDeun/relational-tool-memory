import unittest

import numpy as np
from rtm_repair_oneaudit_verify import p, score, totals


class Verify(unittest.TestCase):
    def test_unbalanced_results(self):
        rng = np.random.default_rng(7116)
        choices = rng.integers(-1, 2, (2, 4, 2, 6, 13, 128), dtype=np.int8)
        choices[1, :, :, :, 1:] = choices[0, :, :, :, 1:]
        idx = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        passes = np.array([True, False])
        actual = totals(choices, idx, passes)
        expected = score.evaluate(choices, idx, p.MIX, passes)
        self.assertEqual(set(actual), set(expected))
        for k in expected:
            np.testing.assert_array_equal(actual[k], expected[k])
