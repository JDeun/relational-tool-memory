import unittest

import numpy as np
import rtm_repair_outcome_score as score


class ScoreTests(unittest.TestCase):
    def test_periods_and_pairing(self):
        a = np.ones((2, 2, 3, 4, 2, 1, 2, 720), np.int8)
        a[..., 240:480] = 0
        a[:, :, 2, ..., 480:] = -1
        e = np.ones((2, 4, 1, 2, 720))
        e[1, 2, 0, 1] *= -1
        x = score.grade(a, e)
        np.testing.assert_allclose(x[1, 1, 2, 2, 1, 0, 1], [0.4, 0.61375, 0.8275])
        np.testing.assert_allclose(x[0, 1, 2, 2, 1, 0, 1], [0.8275, 0.61375, 0.4])
        np.testing.assert_allclose(x[:, :, 1, ..., 1], 0.61375)
        with self.assertRaises(ValueError):
            score.grade(a, e[:, 0])
        with self.assertRaises(ValueError):
            score.grade(a * 2, e)
        e[0] = np.nan
        with self.assertRaises(ValueError):
            score.grade(a, e)

    def test_history_product(self):
        rng = np.random.default_rng(6809)
        a = rng.choice([-1, 1], (48, 2, 16))
        b = rng.integers(2, size=a.shape)
        h = rng.uniform(-0.4, 0.4, (2, *a.shape, 2, 2))
        d = {"history": h, "action": a, "bit": b, **score.src.learn(h, a, b)}
        self.assertLess(score.history_error(d).max(), 1e-12)
        d["p"][0, 0] += 0.1
        with self.assertRaises(AssertionError):
            score.history_error(d)
