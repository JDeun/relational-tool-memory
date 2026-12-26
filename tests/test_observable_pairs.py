import unittest

import numpy as np
import rtm_carry_online_budget_observable_pairs as pairs


class TestPairs(unittest.TestCase):
    def test_hidden_bit(self):
        data = np.arange(2 * 576).reshape(2, 576)
        for mask in pairs.MASKS.values():
            hidden = 7 - mask
            out = pairs.combine(data, mask)
            perm = np.arange(576) ^ hidden
            np.testing.assert_array_equal(pairs.combine(data[:, perm], mask), out)
            np.testing.assert_array_equal(
                out.reshape(2, 72, 4).sum(-1), pairs.trial.collapse(data, 0)
            )
            ix = np.flatnonzero(np.arange(576) & hidden == 0)
            np.testing.assert_array_equal(out, data[:, ix] + data[:, ix ^ hidden])
        with self.assertRaises(ValueError):
            pairs.combine(data, 7)
