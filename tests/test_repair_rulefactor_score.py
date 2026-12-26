import unittest

import numpy as np
import rtm_repair_rulefactor_score as s


class Channel(unittest.TestCase):
    def test_gates(self):
        d = np.full((4, 3, 6), 0.01)
        self.assertTrue(s.passes(d))
        d[0, 0] = -0.03
        d[-1, -1] = 0.1
        self.assertFalse(s.passes(d))
        d[:] = 0
        d[:, :, 0] = 1
        self.assertFalse(s.passes(d))

    def test_design(self):
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        score = np.zeros((4, 4, 2, 128, 5))
        score[2, :, 0, :, 3] = 1 - 2 * idx[:, 2]
        score[2, :, 1, :, 3] = -score[2, :, 0, :, 3]
        f = s.integrate(idx, np.full(16, 2), score)
        for i, e in enumerate([0.05, 0.2, 0.35]):
            np.testing.assert_allclose(f["groups"][:, i, :, 0, 3], 1 - e)
            np.testing.assert_allclose(f["groups"][:, i, :, 1, 3], 0.5 + (0.5 - e) / 4)
        np.testing.assert_array_equal(f["passed"], [True, True, False])
