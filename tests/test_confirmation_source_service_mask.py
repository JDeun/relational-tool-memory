import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_mask as m


class TestMatchedDurationMask(unittest.TestCase):
    def test_mask_invariant_to_history_permutation(self):
        rng = np.random.default_rng(5736)
        x = rng.uniform(-1, 1, (27, 2, 8))
        scrambled = x.copy()
        scrambled[:, 0, :4] = x[:, 0, [3, 2, 1, 0]]
        np.testing.assert_array_equal(m.project(x), m.project(scrambled))
        z = m.project(x)
        self.assertFalse(np.shares_memory(z, x))
        np.testing.assert_array_equal(z[:, 0, 4:], x[:, 0, 4:])
        np.testing.assert_array_equal(z[:, 1], x[:, 1])

    def test_archived_projection(self):
        data = m.base()
        z = m.project(data["x"])
        self.assertEqual(z.shape, (739, 2, 8))
        np.testing.assert_array_equal(np.count_nonzero(z[:, 0, :4]), 0)
        self.assertEqual(len(np.unique(data["ids"])), len(z))
