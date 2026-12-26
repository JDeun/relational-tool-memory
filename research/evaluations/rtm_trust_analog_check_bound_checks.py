"""R1828–29. Independently enumerate actions and both deliveries."""

import unittest

import numpy as np
import rtm_trust_analog_check_bound as bound


class Check(unittest.TestCase):
    def test_optional(self):
        rng = np.random.default_rng(182901)
        a = rng.random(21)
        b = rng.random((7, 21))
        v = bound.ceiling(a, b)
        for j in range(3):
            total = 0.0
            for i in range(7):
                for event in range(7 * j, 7 * j + 7):
                    scores = [a[event] if h == i else b[i, event] for h in range(7)]
                    total += b[i, event] - min(scores)
            self.assertAlmostEqual(v[j], total / 49)

    def test_actions(self):
        rng = np.random.default_rng(182902)
        a = rng.random(14)
        b = rng.random((7, 14))
        p = rng.integers(0, 7, (7, 14))
        loss, hit = bound.score.outcomes(a, b, p)
        self.assertEqual(loss.shape, (2,))
        for j in range(2):
            matches = []
            score = []
            for e in range(7 * j, 7 * j + 7):
                for i in range(7):
                    matches.append(int(p[i, e] == i))
                    score.append(a[e] if p[i, e] == i else b[i, e])
            self.assertAlmostEqual(hit[j], np.mean(matches))
            self.assertAlmostEqual(loss[j], np.mean(score))

    def test_random(self):
        rng = np.random.default_rng(182903)
        a = rng.random(14)
        b = rng.random((7, 14))
        hits, lost = [], []
        for action in range(7):
            loss, hit = bound.score.outcomes(a, b, np.full(b.shape, action))
            lost.append(loss)
            hits.append(hit)
        np.testing.assert_allclose(hits, 1 / 7)
        np.testing.assert_allclose(
            np.mean(lost, axis=0), ((a + 6 * b.mean(0)) / 7).reshape(2, 7).mean(-1)
        )
