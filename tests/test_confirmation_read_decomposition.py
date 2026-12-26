import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_read_decomposition as s


class Decomposition(unittest.TestCase):
    def test_conservation(self):
        a = np.zeros((2, 12))
        b = a.copy()
        b[:, [0, 7, 5]] = [5.0, 6.0, 4.0]
        x, e = s.decompose(a, b)
        np.testing.assert_array_equal(x[0, :6], [5, 4, 2, -1, -1, 1])
        self.assertEqual(e, 0)
        b[1, -3] = 0.1
        with self.assertRaises(AssertionError):
            s.decompose(a, b)

    def test_omitted_axes(self):
        x = np.arange(4 * 4 * 9).reshape(4, 4, 9)
        results = s.exclusions(x)
        for key, axis in (("panel", 0), ("family", 1)):
            for j, row in enumerate(results[key]):
                np.testing.assert_allclose(row, np.delete(x, j, axis).mean((0, 1)))
        for i, row in enumerate(results["cell"]):
            np.testing.assert_allclose(row, np.delete(x.reshape(16, 9), i, 0).mean(0))
