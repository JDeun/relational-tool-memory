import unittest

import numpy as np
import rtm_repair_orientuse_score as s
from rtm_repair_orientuse_counts import totals


class TestQuota(unittest.TestCase):
    def test_panels(self):
        rng = np.random.default_rng(7130)
        for m in (18, 23):
            idx = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
            d = rng.integers(-1, 2, (2, 4, 2, 2, 11, m, 128), dtype=np.int8)
            state = rng.integers(0, 9, (4, 2, 2, 11, 16))
            ok = np.array([True, False])
            target = totals(d, state, idx, ok)
            result = s.evaluate(d, state, idx, s.p.old.old.MIX, s.p.old.NOISE, ok)
            for k, x in target.items():
                np.testing.assert_array_equal(result[k], x)
