import unittest

import numpy as np
from rtm_repair_memowitnessbudget_policy import assign


class TicketTests(unittest.TestCase):
    def test_budget(self):
        t = assign()
        np.testing.assert_array_equal(t, t.swapaxes(0, 1)[..., ::-1])
        self.assertTrue(np.isin(t.sum(-1), [0, 2]).all())
        np.testing.assert_array_equal(
            t[:, :, :, 0, :].sum(-1), t[:, :, :, 1, :].sum(-1)
        )
        np.testing.assert_array_equal(
            t[5, 2, 5], [[2, 0], [1, 1], [2, 0], [1, 1], [0, 0], [0, 0]]
        )
        np.testing.assert_array_equal(
            t[2, 2, 3], [[0, 0], [0, 0], [1, 1], [1, 1], [0, 0], [0, 0]]
        )
