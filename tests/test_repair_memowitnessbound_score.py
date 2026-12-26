import unittest

import numpy as np
from rtm_repair_memowitnessbound_score import gains, table


class Bound(unittest.TestCase):
    def test_aggregation_before_optimizing(self):
        d = np.zeros((2, 13, 13, 13, 2, 3, 8))
        a = np.zeros((13, 13, 13, 2, 3, 5))
        d[:, 1, 1, 1, 1, 2, :] = 0.04
        d[:, 1, 1, 1, 1, 0, :] = -0.05
        a[1, 1, 1, 1, 2, 0] = 1
        y = table(d, a, np.full((2, 8), 0.5))
        np.testing.assert_allclose(y[0, 0], [0.5, 0.54, 0.5, 0.5, 0.54])

    def test_replacement_oracle(self):
        # Only the checked old or recent value carries information.
        for s in range(2):
            c = np.zeros((2, 3, 2, 2, 2, 3, 8))
            for h, b in np.ndindex(2, 2):
                c[:, :, h, b, s, 1] = 2 * (h, b)[s] - 1
            d = gains(c)
            # Initial mean error .21, fresh mean .20, selected half the time.
            self.assertAlmostEqual(d[0, ..., 0].sum(), 0.005)
