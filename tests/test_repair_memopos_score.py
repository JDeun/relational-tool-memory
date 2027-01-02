import unittest

import numpy as np
import rtm_repair_memopos_score as s
import rtm_repair_memopos_verify as v
from test_repair_memopos_policy import sample


class EvaluationTest(unittest.TestCase):
    def test_independent(self):
        z = s.p.policy(*sample())
        a = s.evaluate(z)
        for k, t in v.rebuild(z).items():
            np.testing.assert_array_equal(
                a[k][..., :7] if k in ("accuracy", "byDomain") else a[k], t
            )

    def test_transfer(self):
        z = s.p.policy(*sample())
        z["paths"][:] = 0
        z["votes"][:] = 0
        for j in (0, 4):
            z["paths"][:, :16, ..., j] = np.array([1, -1])
        a = s.evaluate(z)
        self.assertTrue(a["positionValid"].all())
        self.assertTrue((a["positionChange"] == [0.5, 0]).all())
        self.assertFalse(a["unique"].any())
        z["paths"][:, 16:, ..., 0] = np.array([-1, 1])
        a = s.evaluate(z)
        self.assertTrue((a["positionValid"] == [True, False, False]).all())

    def test_both_languages(self):
        z = s.p.policy(*sample())
        z["votes"][:] = 0
        z["votes"][:, :, 0, ..., 0] = np.where(
            np.eye(2, dtype=bool)[:, :, None, None],
            np.array([1, -1]),
            np.array([1, -1])[:, None],
        )
        self.assertFalse(s.evaluate(z)["unique"].any())
        z["votes"][:, :, 1] = z["votes"][:, :, 0]
        self.assertTrue(s.evaluate(z)["unique"].all())
