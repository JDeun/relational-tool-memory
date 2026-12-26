import unittest

import numpy as np
import rtm_carry_online_budget_stream_feedback_paths as m


class FeedbackPathsTests(unittest.TestCase):
    def test_mixture_loss(self):
        rng = np.random.default_rng(5387)
        h = np.broadcast_to(np.arange(8).reshape(2, 1, 4), (2, 5, 4))
        b = rng.integers(9, size=h.shape)
        on = h % 2 == 0
        q = rng.random((3, *h.shape))
        w, a, c = m.moments(h, b, on, q, 8)
        self.assertLess(m.audit(h, b, on, q, w, a, c), 1e-12)
        self.assertAlmostEqual(w.sum(), 4.0)
        with self.assertRaises(ValueError):
            m.moments(h, b, on, -q, 8)

    def test_second_moment(self):
        h = np.zeros((1, 2, 1), int)
        q = np.array([0.0, 1.0]).reshape(1, 1, 2, 1)
        w, a, c = m.moments(h, h, h == 0, q, 1)
        self.assertEqual(a.sum(), 0.5)
        self.assertEqual(c.sum(), 0.5)
        self.assertEqual(w.sum(), 1.0)
