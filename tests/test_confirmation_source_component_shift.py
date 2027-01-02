import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_component_shift as c


class ComponentShiftTest(unittest.TestCase):
    def test_distinct_path_holdout(self):
        q = np.array([0.18, 0.3])
        sig, laws = c.mirror.distributions(q, c.PATHS)
        np.testing.assert_array_equal(sig[0], [[4, 2, 6], [7, 3, 5], [12, 1, 7]])
        np.testing.assert_array_equal(sig[1], [[28, 6, 2], [25, 5, 3], [20, 7, 1]])
        self.assertEqual(
            len(
                {
                    c.mirror.flips.signature(x)
                    for group in (*c.PATHS, *c.mirror.PATHS)
                    for x in group
                }
            ),
            12,
        )
        sample = c.mirror.flips.sample
        x = sample(laws[1], q, 1, 1, 0, run=5662)
        np.testing.assert_array_equal(x, sample(laws[1], q, 1, 1, 0, run=5662))
        self.assertFalse(np.array_equal(x, sample(laws[1], q, 1, 1, 0)))
        with self.assertRaises(ValueError):
            sample(laws[1], q, 1, 1, 0, run=5661)
