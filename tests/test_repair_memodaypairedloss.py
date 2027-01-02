"""Control paired weighting, direction changes and both-correct statistics."""

import unittest

import numpy as np
import rtm_repair_memodaypairedloss_data as d
import rtm_repair_memodaypairedloss_normal as normal
import rtm_repair_memodaypairedloss_score as score
import rtm_repair_memodaypairedloss_verify as verify

eq = np.testing.assert_array_equal


class PairedLossTest(unittest.TestCase):
    def test_weight_one_recovers_reference(self):
        obs, train, old = [d.old.read(n) for n in (9117, 9118, 9119)]
        heads = d.learn(obs, train, old)
        wrong = heads["internal_w"].copy()
        wrong[0, 5] += 0.01
        with self.assertRaises(ValueError):
            normal.check(obs, train, old, heads | {"internal_w": wrong})
        with self.assertRaises(ValueError):
            normal.check(obs, train, old, heads | {"f16_sd": heads["f16_sd"] + 1})

    def test_direct_solution(self):
        rng = np.random.default_rng(2026)
        p, n = rng.normal(size=(2, 6, 3, 7))
        y = 1 - 2 * rng.integers(2, size=(6, 3))
        got = d.weighted(p, n, y, 4)
        for lang in (0, 1):
            a, b = (x[lang::2].reshape(-1, 7) for x in (p, n))
            z = np.vstack([a, b])
            mu, sd = z.mean(0), z.std(0)
            mid = (a + b - 2 * mu) / sd / 2
            delta = (a - b) / sd / 2
            w = np.linalg.solve(
                delta.T @ delta + 4 * mid.T @ mid + 0.7 * np.eye(7),
                delta.T @ y[lang::2].ravel(),
            )
            np.testing.assert_allclose(w, got[lang], atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            d.weighted(p, n, y, -1)

    def test_evidence(self):
        x = d.experience()
        a = verify._directions(x)
        eq(a[0], a[2])
        eq(a[0, 0], -a[0, 1])
        self.assertEqual(int((a[0, 0] != a[1, 0]).sum()), 32)
        x["right"][0, 0, 0, 0, 1] ^= 1
        with self.assertRaises(AssertionError):
            verify._directions(x)

    def test_same_action_can_hide_errors(self):
        dct = np.tile(np.array([1, -1])[None, :, None], (3, 1, 64))
        target = np.ones((64, 4), int)
        pred = np.zeros((3, 10, 2, 64, 4), int)
        pred[:, :, 0] = 1
        pred[:, 0] = 1 - pred[:, 0]
        pred[:, -1] = 1
        states = {"pred": pred, "scores": 2 * pred - 1, "direction": dct}
        g = np.zeros((24, 4))
        s = score.grade(states, target, g)
        self.assertEqual(s["same"][0, 0], 0)
        self.assertEqual(s["wrong"][0, 0], 256)
        self.assertEqual(s["same"][0, -1], 256)
        self.assertFalse(s["improved"])
        self.assertTrue(s["restored"])
        states["scores"][2, 0, 0, 0, 0] = 2
        g[0, 0] = 1
        s = score.grade(states, target, g)
        self.assertFalse(s["general"])
        self.assertFalse(s["restored"])
