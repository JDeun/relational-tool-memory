import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_reversal as m


class Reversal(unittest.TestCase):
    def test_directions(self):
        z = np.broadcast_to(np.arange(12)[:, None, None], (12, 3, 8))
        q = m.routes(z, np.arange(8))
        self.assertEqual(q.shape, (8, 3, 8))
        for row, want in zip(
            q,
            (
                [7, 0, 0, 7],
                [7, 0, 7, 7],
                [7, 7, 0, 7],
                [0, 7, 7, 0],
                [7, 2, 2, 7],
                [7, 3, 3, 7],
                [7, 5, 5, 7],
                [7, 8, 8, 7],
            ),
            strict=True,
        ):
            np.testing.assert_array_equal(row, np.tile(want, (3, 2)))
        with self.assertRaises(ValueError):
            m.routes(z, np.arange(8) + 1)

    def test_cluster_sensitivity(self):
        a = np.ones((4, 256, 5))
        b = m.sensitivity(a)
        self.assertTrue(b["consistent"])
        self.assertEqual(b["supported"], 1024)
        np.testing.assert_allclose(b["topTenShare"], 10 / 1024)
        a[..., 3] = 0
        a[3, 47, 3] = 2
        s = m.sensitivity(a)
        self.assertFalse(s["consistent"])
        self.assertEqual(s["leaveFamily"][1][3], 0)
        self.assertEqual(s["leaveHistoryMin"][3], 0)
        self.assertEqual(s["topTenShare"][0], 1)
        self.assertEqual(s["positive"][0], 1)
        self.assertEqual(s["positive"][1], 1024)
