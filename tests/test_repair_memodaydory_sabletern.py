import unittest

import numpy as np
import rtm_repair_memodaydory_sabletern as r


class Gain(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(r.exact(), [729, 249, "1/2"])
        self.assertLess(r.trial(108399001)[-1], 1.0e-12)

    def test_deadline(self):
        p = np.full((1, 2), 0.5)
        t = np.broadcast_to(np.array([1.0, -1.0])[None, :, None], (1, 2, 4))
        rate = np.array([[[1.0, 0.0], [0.5, 0.5]]])
        u, s, z, *_ = r.detail(p, t, rate, np.zeros((8, 2)))
        self.assertTrue(s.all())
        self.assertFalse(z[:, ::2].any())
        self.assertTrue(z[:, 1::2].all())
        self.assertGreater(u[0, 0], u[0, 1])
