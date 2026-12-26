import unittest

import numpy as np
import rtm_repair_rulefresh_score as s


class Gates(unittest.TestCase):
    def test_both_groups_required(self):
        g = np.full((2, 2, 12, 8, 5, 6), 0.5)

        def result():
            return s.compare_partial(g, np.array([True, False]))["partial"]

        g[1, :, :, 6:, 4, 3] = 0.54
        np.testing.assert_array_equal(result(), [[True, True], [False, False]])
        g[1, :, :, 7, 4, 4] = 0.54
        g[1, :, :, 6, 4, 4] = 0.40
        np.testing.assert_array_equal(result()[0], [True, False])
        g[1, :, 0, :, 4, 3] = 0.42
        self.assertFalse(result().any())
