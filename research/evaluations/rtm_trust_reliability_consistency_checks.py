"""Check the sign likelihood, transfer labels, ridge and paired error units."""

import unittest

import numpy as np
import rtm_trust_reliability_consistency_score as score

test = score.test


class ConsistencyTests(unittest.TestCase):
    def test_odds(self):
        s = np.array([[0, 0.4, -0.2, 0.8]])
        u = s.copy()
        r, i = test.detect(s, u, 0.5)
        self.assertEqual(r[0, 0], 0)
        a = np.exp(-((0.4 + 0.4) ** 2) / (2 * 0.5))
        self.assertAlmostEqual(r[0, 1], a / (63 + a))
        self.assertAlmostEqual(i[0, 1], a / (8 + a))
        s[0, 2:] *= -1
        other, _ = test.detect(s, u, 0.5)
        np.testing.assert_array_equal(r[:, :2], other[:, :2])
        self.assertGreater(other[0, 2], r[0, 2])

    def test_fit(self):
        x = np.array([[2.0, 1.0], [2.0, -1.0]])
        w, c = test.fit(x, x)
        np.testing.assert_allclose(w, [[0, 0], [0, 2 / 3]])
        np.testing.assert_allclose(c, [2, 0])
        self.assertEqual(test.features(np.zeros((3, 16))).shape, (3, 152))

    def test_identity_and_recovery(self):
        p = np.zeros((2, 4, 64, 64))
        p[1, 2, :, 16:40] = 0.5
        p[1, 0, :, 16:40] = 0.25
        r = np.zeros((2, 64, 64))
        r[1, :, 16:40] = 0.9
        y = np.zeros((64, 64))
        old = np.zeros((6, 64, 64))
        out = score.transport(p, r, old, y, np.ones((3, 64)))
        self.assertTrue(out["transportPass"])
        self.assertAlmostEqual(out["distanceRatio"], 0.25)
        self.assertAlmostEqual(out["methods"]["switch"]["mitigation"]["gain"], 3 / 16)
        p[0, 0] = 1
        self.assertFalse(
            score.transport(p, r, old, y, np.ones((3, 64)))["transportPass"]
        )
