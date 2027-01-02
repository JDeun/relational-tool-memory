import unittest

import numpy as np
import rtm_carry_online_budget_stream_contribution as m


class ContributionTests(unittest.TestCase):
    def test_common_change(self):
        names = ["matched", *m.CONTROL, "old_blend", *("old_" + k for k in m.CONTROL)]
        x = np.arange(30, dtype=float).reshape(3, 10)
        np.testing.assert_array_equal(m.diffs(x, names), np.zeros((3, 4)))
        x[:, 0] += 2
        x[:, 1] += 3
        np.testing.assert_array_equal(m.diffs(x, names), np.tile([-1, 2, 2, 2], (3, 1)))
        np.testing.assert_array_equal(
            m.diffs(x[:, ::-1], names[::-1]), m.diffs(x, names)
        )
        with self.assertRaises(ValueError):
            m.diffs(x, names[:-1])

    def test_paired_bootstrap(self):
        x = np.zeros((2, 4, 4, 2, 4))
        x[0, :, :, 0, 0] = np.arange(4)[:, None]
        x[1, :, :, 1, 2] = 2
        avg, se, ok, c = m.intervals(x)
        self.assertEqual(avg[2, 0, 0], 0.75)
        self.assertEqual(avg[2, 1, 2], 1.0)
        self.assertEqual(ok.sum(), 2)
        self.assertAlmostEqual(se[0, 0, 0], 2 * se[2, 0, 0])
        self.assertGreater(c, 1.0)
