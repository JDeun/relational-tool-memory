import unittest

import numpy as np
import rtm_repair_memodaysignreset_fit as fit


class RestartTest(unittest.TestCase):
    def setUp(self):
        self.g = fit.direct.graphs()
        self.idx = fit.direct.transition(self.g)

    def test_no_evidence(self):
        zero = np.zeros((8, 8), int)
        p, m = fit.restart(self.g, self.idx, 0, 0.6, (zero, zero))
        np.testing.assert_allclose(p, [0.5, 0.25, 0.25])
        np.testing.assert_allclose(
            m,
            0.5 * self.g[0] + 0.25 * self.g[self.idx[0]].mean(0) + 0.25 * np.eye(8),
            atol=1e-12,
        )

    def test_replaced(self):
        c = 30 * (1 - np.eye(8, dtype=int))
        target = self.g[-1]
        p, m = fit.restart(self.g, self.idx, 0, 0.6, (c * target, c))
        self.assertGreater(p[2], 0.9999)
        np.testing.assert_allclose(m, target, atol=1e-6)

    def test_old(self):
        c = 30 * (1 - np.eye(8, dtype=int))
        p, m = fit.restart(self.g, self.idx, 0, 0.6, (c * self.g[0], c))
        self.assertGreater(p[0], 0.999)
        np.testing.assert_allclose(m, self.g[0], atol=1e-6)
