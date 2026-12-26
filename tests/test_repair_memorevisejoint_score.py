import unittest

import numpy as np
import rtm_repair_memorevisejoint_score as s


class Test(unittest.TestCase):
    def test_counts(self):
        v = np.zeros((2, 64, 2, 2, 2, 17))
        for t in range(2):
            v[:, :, :, t, :, 0] = 1 - 2 * t
        y = s.evaluate({"vote": v})
        np.testing.assert_allclose(
            y["flips"][0, 0, :, 0, 1], np.asarray(s.RATES)[:, 0] / 2
        )
        np.testing.assert_array_equal(y["keep"], True)

    def test_fail(self):
        with self.assertRaises(ValueError):
            s.evaluate({"vote": np.zeros(1)})
