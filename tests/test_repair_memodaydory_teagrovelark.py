import unittest

import numpy as np
import rtm_repair_memodaydory_teagrovelark as e


class Destination(unittest.TestCase):
    def test_preserve(self):
        S = np.array([[[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]]])
        ab = e.endpoints(S)
        x, d = e.transfer(S, ab, np.array([0, 1]), np.array([0, 2]))
        np.testing.assert_array_equal(x[0, 0], S[0, 0])
        np.testing.assert_allclose(x.sum(2), 1.0)
        self.assertAlmostEqual(x[0, 1, 2], 2.8 / 7.0)
        self.assertAlmostEqual(d[1], -0.1)

    def test_perfect(self):
        S = np.array([[[0.05, 0.45, 0.5], [0.5, 0.1, 0.4]]])
        ab = e.endpoints(S)
        P = np.array([[0.1, 0.44, 0.46], [0.85, 0.1, 0.05]])
        w = np.array([[0.5, 0.2], [0.2, 0.1]])
        pub = np.array([0, 0])
        c = e.priorities(P, w, np.array([True, False]), pub, ab, S)
        for i, (a, b) in enumerate(ab.T):
            l, r = S[0, i, [a, b]]
            entries = []
            for step in (r, -l):
                score = P[0].copy()
                score[a] += w[0, i] * step
                score[b] -= w[0, i] * step
                entries.append(score.max())
            ref = (l * entries[0] + r * entries[1]) / (l + r)
            self.assertAlmostEqual(c[i], (ref - P[0].max()) * P[1, 0])

    def test_updates(self):
        s = 208556001
        trained = e.a.c.fit(s + 50)
        for k in (0, 3, 7):
            out = e.trial(s + 100 * k, k, trained, e.fast.sensor.learn(s), 64)
            self.assertEqual(out["info"]["destination"][0], 96)
            self.assertEqual(out["scores"]["routed"][0], out["scores"]["afterroute"][0])
