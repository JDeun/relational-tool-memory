import unittest

import numpy as np
import rtm_repair_peercheck_policy as p


class Paths(unittest.TestCase):
    def test_law(self):
        a, m = p.fit()
        np.testing.assert_allclose(a.sum(-1), 1)
        np.testing.assert_allclose(a @ np.arange(16), 15 * (0.2 + 0.4 * (1 - p.LEVELS)))
        self.assertTrue((np.diff(m) < 0).all())

    def test_visibility(self):
        q = np.full((4, 16), 0.5)
        shown = np.broadcast_to(p.H[:, :, None, None], (4, 2, 2, 16)).copy()
        shown[:, :, 1] *= -1
        x = p.decisions(q, shown, p.fit()[1])
        np.testing.assert_array_equal(x[..., 1], x[..., 6])
        self.assertTrue((x[..., 2] == np.arange(4)[None, :, None, None, None]).all())
        self.assertTrue((x[:, 0, :, 0, :, 3] == 0).all())
        self.assertTrue((x[:, 0, :, 1, :, 3] != 0).all())
        y = p.decisions(q, shown, np.full(16, 0.7))
        np.testing.assert_array_equal(y[..., 0], y[..., 1])
        self.assertTrue((y[..., 1] == y[..., 2]).all())
        self.assertTrue((x[:1, 0, :, 1, :, 0] == 0).all())
        self.assertTrue((x[-1:, 0, :, 1, :, 0] != 0).all())
        with self.assertRaises(ValueError):
            p.decisions(-q, shown, p.fit()[1])
