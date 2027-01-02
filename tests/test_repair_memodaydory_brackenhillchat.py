import unittest

import numpy as np
import rtm_repair_memodaydory_brackenhillchat as f


class Trust(unittest.TestCase):
    def test_zero(self):
        self.assertTrue(np.all(f.filter3(np.ones((8, 5, 3))) == 0))

    def test_matrix(self):
        for k in range(8):
            v = f.evidence(f.history(171156001 + k, k, 96), f.d.COEF)
            np.testing.assert_allclose(f.direct(v), f.filter3(v), atol=2e-12)
            np.testing.assert_allclose(
                f.filter3(v[:, :, ::-1]), -f.filter3(v), atol=2e-12
            )

    def test_transfer(self):
        model = f.c.fit(171156101)
        for k in range(8):
            f.trial(171156121 + k, k, model, 64)
