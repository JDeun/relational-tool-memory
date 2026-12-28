import unittest

import numpy as np
import rtm_repair_memodaydory_amberswift as q


class Choice(unittest.TestCase):
    def test_equal(self):
        r = np.full((3, 12), 0.35)
        w = np.array([0.5, 0.25, 0.25])
        np.testing.assert_allclose(q.gain(r, w), 0.0, atol=1e-14)

    def test_independent(self):
        rng = np.random.default_rng(83199001)
        m = q.h.maps(q.d.train(rng))
        data = q.reference(rng, 3)
        for n in (12, 48):
            w, t = q.policy(m.reshape(3, 12), data, False, False, n)
            np.testing.assert_allclose(
                q.h.update(m, data[: n // 12].reshape(-1, 2, 3, 2))[0], w
            )
            self.assertEqual(t, n)

    def test_skip(self):
        m = np.full((3, 12), 0.01)
        m[0, 0] = 0.99
        w, n = q.policy(m, np.ones((1, 12)), True, True, 48)
        self.assertEqual(n, 1)
        self.assertGreater(w[0], 0.97)
