import unittest

import numpy as np
import rtm_repair_rulebatch_score as s


class Channels(unittest.TestCase):
    def test_faults(self):
        f = s.p.timing.inputs()[0]
        prob = s.mix(f, s.p.actions(f))
        np.testing.assert_allclose(prob.sum(3), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            prob[0, ..., :5],
            s.p.timing.trust.integrate(f)["mix"].sum(2),
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(prob[0, ..., 3], prob[1, ..., 3], atol=1e-12, rtol=0)
        for slot in (0, 11):
            np.testing.assert_allclose(
                prob[:, :, slot, :, 6], prob[:, :, slot, :, 3], atol=1e-12, rtol=0
            )

    def test_gates(self):
        g = np.full((2, 2, 12, 8, 7, 250), 0.5)
        g[:, 1, :, :, 5, 3] = 0.55
        g[:, 1, :, :, 6, 3] = 0.61
        passed = np.array([True, False])
        flags = s.gates(g, passed)
        self.assertTrue(flags["trust"][:, 0].all())
        self.assertFalse(flags["trust"][:, 1].any())
        g[0, 0, 1, :, 5, 3] = 0.481
        self.assertFalse(s.gates(g, passed)["trust"][0].any())
