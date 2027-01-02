import unittest

import numpy as np
import rtm_repair_memofield_score as s


class Both(unittest.TestCase):
    def test_orientation_and_safety(self):
        r = [
            {"force": np.zeros((24, 3)), "control": np.zeros((24, 4))} for i in range(2)
        ]
        v = np.zeros((2, 64, 2, 2, 2, 10), np.int8)
        v[..., 0] = [[1, -1], [-1, 1]]
        v[..., 1] = 1
        r[0]["force"][:2, 1] = 1
        a = s.evaluate({"vote": v}, r)
        self.assertTrue(a["superior"].all())
        np.testing.assert_array_equal(a["disagreement"][0, :2], [0, 1])
        np.testing.assert_array_equal(a["preserved"], [False, True])
        v[..., 4] = v[..., 0]
        self.assertFalse(s.evaluate({"vote": v}, r)["superior"].any())
