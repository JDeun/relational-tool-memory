import unittest

import numpy as np
import rtm_trace_audit as audit
import rtm_trace_score as s


class TraceScoreTests(unittest.TestCase):
    def test_pool_exhaustion(self):
        bits, _ = s.high_tools()
        c = np.full((2, 12, 4, 128, 24), True)
        c[:, ::2] = False
        r = np.zeros((4, 128, 24, 2))
        hi = np.zeros((128, 192), int)
        hi[:, :60] = 1
        p, f, t = s.evaluate(c, r, hi, bits)
        np.testing.assert_allclose(f[:, 1::2, :, 3], 4 / 384)
        np.testing.assert_allclose(p[:, ::2], 464 * 0.06 / 384)
        np.testing.assert_allclose(t[:, 1::2, :, :, :20], 0)
        np.testing.assert_allclose(t[:, 1::2, :, :, -4:], 0.65)
        state = np.full((4, 128, 24, 8), 1)
        self.assertLess(audit.verify(state, hi, c, p, f), 1e-12)
        p[0, 0, 0, 0] += 0.01
        with self.assertRaises(ValueError):
            audit.verify(state, hi, c, p, f)

    def test_gate_conjunction(self):
        cost = np.full((2, 12, 4, 128), 0.4)
        cost[:, 0] = 0.37
        rates = np.zeros((2, 12, 4, 4))
        self.assertTrue(s.compare(cost, rates)["unique"].all())
        cost[0, 5, 2] = 0.36
        rates[1, 0, 0, 2] = 0.01
        z = s.compare(cost, rates)
        self.assertFalse(z["unique"].any())
        np.testing.assert_array_equal(z["relation"], [True, False])
