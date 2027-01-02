import unittest

import numpy as np
from rtm_repair_memodaybudgetpair_policy import allocate


class AllocationTest(unittest.TestCase):
    def test_exact_per_group(self):
        mask = np.tile([0, 1, 0, 0, 1, 1, 0, 0], 8)
        w = allocate(mask)
        np.testing.assert_array_equal(w.sum(2), 1.0)
        np.testing.assert_array_equal(w[3, :, 2], mask)
        np.testing.assert_array_equal(w[5, mask == 1, 2], 0.0)
        np.testing.assert_allclose(w[3:, :, 2].reshape(3, 8, 8).sum(-1), 3.0)

    def test_bad_schedule(self):
        with self.assertRaises(ValueError):
            allocate(np.arange(64) < 24)
