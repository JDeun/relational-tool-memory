import unittest

import numpy as np
import rtm_repair_latetrust_score as s


class Noisy(unittest.TestCase):
    def test_all_methods(self):
        x = np.zeros((16, 2, 7, 68))
        x[:, :, 6, 46] = 0.8
        x[:, :, 6, 1] = 0.3
        x[:, :, 3, 67] = 0.9
        r = s.clean.contrasts(x, True)
        np.testing.assert_allclose(
            r["delta46"][0], [0.8, 0.8, 0.8, 0.8, 0.5, 0.8, -0.1]
        )
        self.assertFalse(s.clean.gates(r, np.ones(2, bool), True)["both"].any())
