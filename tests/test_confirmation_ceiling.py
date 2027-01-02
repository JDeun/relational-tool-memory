import itertools
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_ceiling as m


class Oracle(unittest.TestCase):
    def test_one_decision(self):
        v = np.zeros((32, 64, 26))
        v[1, :32, 0] = 1
        v[1, 32:, 0] = -1
        v[2, :, 0] = 0.25
        v[3, :, 8] = 0.5
        for cap in (0, 1, 2, 4, 32):
            outcome, pick = m.oracle(v, (0, 8), cap)
            self.assertEqual(pick[1], m.BASE)
            self.assertEqual(np.count_nonzero(pick != m.BASE), min(cap, 2))
            brute = max(
                sum(v[i, :, a].sum() for i, a in enumerate(z))
                for z in itertools.product((0, 8, m.BASE), repeat=4)
                if sum(a != m.BASE for a in z) <= cap
            )
            self.assertEqual(outcome.sum(), brute)

    def test_bad(self):
        with self.assertRaises(ValueError):
            m.oracle(np.ones((32, 64, 26)), (0,), 33)
        with self.assertRaises(ValueError):
            m.combine([])

    def test_combined(self):
        x = np.zeros((2, 2, 2, 256, 64, 26))
        x[..., 0] = 1
        x[..., 15] = 2
        masks = {k: np.ones((256, 64), bool) for k in m.score.WINDOWS}
        panel = m.panel(x, masks)
        d = m.combine([panel] * 4)
        np.testing.assert_array_equal(d["means"][0][0], np.array(m.CAPS) / 32)
        np.testing.assert_array_equal(d["means"][1][2], np.array(m.CAPS) / 16)
        np.testing.assert_array_equal(d["changes"][0][0], 128 * np.array(m.CAPS))
        np.testing.assert_array_equal(d["changes"][1][3], 0)
