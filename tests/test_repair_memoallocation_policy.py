import unittest

import numpy as np
import rtm_repair_memoallocation_policy as p


class AuditOrder(unittest.TestCase):
    def test_schedule(self):
        rows, worlds = p.pairs()
        self.assertEqual(rows.shape, (24576, 2))
        self.assertTrue((rows[:, 0] < rows[:, 1]).all())
        np.testing.assert_array_equal(rows[:, 0] % 16, rows[:, 1] % 16)
        np.testing.assert_array_equal(rows[:, 0] // 64, rows[:, 1] // 64)
        self.assertEqual(
            len({tuple(x) for x in np.column_stack([rows, worlds])}), 24576
        )

    def test_no_peeking(self):
        m = np.zeros((2, 4, 1024, 36))
        m[0, 0, 0, 0] = -1
        m[0, 2, 16, 0] = 3
        z = p.policy(m)
        np.testing.assert_array_equal(z["order"][0, 0], [1, 0, 0, 0])
        self.assertEqual(z["order"][32, 0, 0], -1)
        self.assertFalse(z["order"][:, 1].any())
        m[0, 1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            p.policy(m)
