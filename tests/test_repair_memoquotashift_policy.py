import unittest

import numpy as np
from rtm_repair_memoquotashift_policy import weights


class Mass(unittest.TestCase):
    def test_equal_observation(self):
        flag, past, mode = np.indices((2, 2, 4))
        _, w = weights(*(np.tile(x.flatten(), 4) for x in (mode, past, flag)))
        np.testing.assert_array_equal(w[:, :2], 1 / 64)
        np.testing.assert_array_equal(w.reshape(9, 16, 4)[:, :, 2:].sum(-1), 1 / 32)
        np.testing.assert_array_equal(w[:, 2], w[:, 7])
        np.testing.assert_array_equal(w[:, 2], w[:, 11])
        np.testing.assert_array_equal(w[:, 2], w[:, 14])
        self.assertEqual(w[8, 2], 1 / 32)
        self.assertEqual(w[0, 2], 0)
