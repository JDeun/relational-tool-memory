import unittest

import numpy as np
from rtm_repair_memooriginbound_verify import band


class Bounds(unittest.TestCase):
    def test_symmetric(self):
        m, b = band(np.tile([0.005, 0.009], (3, 64, 1)))
        np.testing.assert_allclose(m[:, 2], 0.007)
        np.testing.assert_allclose(b.mean(-1), m)
        self.assertGreater((b[..., 1] - m).min(), 0.01)
