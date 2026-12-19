import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_refresh as f


class TestRefresh(unittest.TestCase):
    def test_controls(self):
        x = np.random.default_rng(5488).random((5, 7, 2, 8))
        r = f.rotate(x)
        np.testing.assert_array_equal(r[:, 0], x)
        for s in (1, 2):
            np.testing.assert_array_equal(r[:, s, :, 1], x[:, :, 1])
            np.testing.assert_array_equal(
                r[:, s, :, 0, 4:7], np.roll(x[:, :, 0, 4:7], s, axis=-1)
            )

    def test_collapse(self):
        index = np.array([0, 1, 0, 2])
        np.testing.assert_array_equal(
            f.mapping(index, np.array([4, 4, 4, 6]), 3), [4, 4, 6]
        )
        with self.assertRaises(AssertionError):
            f.mapping(index, np.array([4, 4, 8, 6]), 3)
