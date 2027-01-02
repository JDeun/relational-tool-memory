import unittest

import numpy as np
import rtm_repair_queryshift_score as s
from rtm_repair_queryshift_counts import audit
from test_repair_writevalue_score import fixture


class PairedChecks(unittest.TestCase):
    def test_full_and_subset_scores(self):
        idx, bank, grid, state, _, mass = fixture()
        extra = np.random.default_rng(7256).integers(
            -1, 2, (2, 4, 246, 128), dtype=np.int8
        )
        args = (
            idx,
            np.concatenate([bank, grid, extra], axis=2),
            state,
            mass,
            np.array([True, False]),
        )
        actual = s.evaluate(*args)
        self.assertFalse(actual["accepted"][:, 1].any())
        for k, v in audit(*args).items():
            np.testing.assert_allclose(v, actual[k], atol=1e-12, rtol=0)
        for col in (13, 45, 46):
            first = s.evaluate(*args)["mean"][0, :, col]
            sign = 1 - 2 * idx[:, 2]
            np.testing.assert_array_equal(
                first, ((1 + bank[:, 0, col] * sign) / 2).mean(-1)
            )
