import unittest

import numpy as np
import rtm_repair_memodaydory_pineknot as a


class Ties(unittest.TestCase):
    def test_zero(self):
        p = np.ones((1, 3, 8, 3)) / 3
        p[:, :, :, 0] = 0
        p[:, :, :, 1] += 1 / 3
        np.testing.assert_allclose(a.js(p), 0, atol=1.0e-14)
        x = np.eye(3)[None, :, None, :]
        np.testing.assert_allclose(a.js(x), a.kl(x))
        np.testing.assert_allclose(a.js(x), np.log(3))

    def test_available(self):
        m = np.array([[True, True, False]])
        r = np.array([[2, 1, 0]])
        self.assertEqual(a.choose(m, r, np.array([[0.1, 0.1, 1.0]]))[0].item(), 1)
        self.assertEqual(a.choose(m, r, np.array([[0.2, 0.1, 1.0]]))[0].item(), 0)
