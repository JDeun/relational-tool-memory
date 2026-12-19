"""Check grouping, weighting and fallback of record-level controls."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_neutral_cells as study


class Cells(unittest.TestCase):
    def test_weight(self):
        z = np.ones((1, 1, 3, 6, 4))
        z[:, :, 1] = 0.25
        z[:, :, 2] = 0.0
        label = np.array([[[0, 1, 1]]])
        mean, cell, count = study.fit([(label, z)], np.array([0.5, 0.25, 0.25]))
        np.testing.assert_array_equal(count, [0.5, 0.5, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(mean, 0.5625)
        np.testing.assert_allclose(cell[0], 1.0)
        np.testing.assert_allclose(cell[1], 0.125)
        np.testing.assert_array_equal(cell[7], mean)

    def test_order(self):
        x = np.zeros((8, 4, 20))
        x[:, :, 1] = (np.arange(8) % 4)[:, None] / 3.0
        x[:, :, 2] = (np.arange(8) >= 4)[:, None]
        np.testing.assert_array_equal(study.cells(x), np.arange(8))
        x[1, -1, 2] = 1
        with self.assertRaises(AssertionError):
            study.cells(x)


if __name__ == "__main__":
    unittest.main()
