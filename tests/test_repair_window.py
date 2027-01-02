import unittest

import numpy as np
import rtm_repair_window_verify as test


class TestWindow(unittest.TestCase):
    def test_threshold(self):
        for n, k in ((8, 3), (32, 11), (128, 41)):
            self.assertFalse(test.policy.decide(n, k - 1)[1])
            self.assertTrue(test.policy.decide(n, k)[1])

    def test_no_current_bit(self):
        h = test.history
        states = h.sequences()
        p = np.array([0.2342795, 0.40365004])
        for n in (8, 32, 128):
            high, v = h.prior_count(states, n, p)
            self.assertEqual(high[0, 128], 0)
            self.assertEqual(high[0, 129], 1)
            self.assertEqual(high[0, 256], n)
            self.assertEqual(high[1, 256], 0)
            states2 = states.copy()
            states2[:, 256:] = 1 - states2[:, 256:]
            other = h.prior_count(states2, n, p)[1]
            np.testing.assert_array_equal(v[:, :129], other[:, :129])
            self.assertFalse(np.array_equal(v[:, 129], other[:, 129]))

    def test_late_single_reader_veto(self):
        x = np.zeros((6, 2, 384, 3, 3))
        x[3:5, :, :, :, -1] = 0.14
        x[0, 1, -64:, 2, -1] = 0.011
        d = test.detail.summarize(x)
        np.testing.assert_array_equal(d["passed"], [True, True, False])
        np.testing.assert_array_equal(d["rules"][0, 2], [True, True, True, False])
