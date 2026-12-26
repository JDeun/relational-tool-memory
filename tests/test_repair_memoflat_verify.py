import unittest

import numpy as np
import rtm_repair_memoflat_score as s
import rtm_repair_memoflat_verify as v
from test_repair_memoflat_policy import sample


class AuditTest(unittest.TestCase):
    def test_recount(self):
        r = sample()
        rng = np.random.default_rng(8)
        for row in r:
            row["scale"][..., 0] = rng.integers(0, 3, row["scale"][..., 0].shape)
            row["channels"][..., 1] = rng.integers(-1, 2, row["channels"][..., 1].shape)
        z = s.p.policy(r)
        y = s.evaluate(z)
        v.verify(r, z, y)
        y["pairs"][0, 0] += 1
        with self.assertRaises((AssertionError, ValueError)):
            v.verify(r, z, y)
