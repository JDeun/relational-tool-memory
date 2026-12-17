"""Deterministic invariants for cause supervision."""

import unittest

import numpy as np
import rtm_trust_supervised_score as s


class CauseCheck(unittest.TestCase):
    def test_recovery(self):
        rng = np.random.default_rng(1203)
        x = rng.dirichlet(np.ones(8), 64)
        x[0] = np.array([0.4, 0.6, 0, 0, 0, 0, 0, 0])
        x[1] = np.array([0, 0, 0.1, 0.2, 0.1, 0.6, 0, 0])
        x[2] = np.array([0.1, 0.2, 0.1, 0.2, 0.1, 0, 0.15, 0.15])
        rows = np.tile(x / 2, (1, 2))
        (raw, normalized), _, g = s.train.features(rows)
        self.assertEqual(g[0], 0)
        self.assertEqual(g[1], 1)
        self.assertAlmostEqual(g[2], 4 / 7)
        np.testing.assert_array_equal(raw[0], normalized[0])
        np.testing.assert_allclose(
            normalized[1:, 10:14].sum(1), 0.5, atol=1e-12, rtol=0
        )
        for cut in (1, 4, 17, 59):
            (a, c), _, q = s.train.features(rows[:cut])
            np.testing.assert_array_equal(raw[:cut], a)
            np.testing.assert_array_equal(normalized[:cut], c)
            np.testing.assert_array_equal(g[:cut], q)

    def test_twins(self):
        phase = np.zeros((64, 2, 64), int)
        phase[:, 0, 5:23] = 1
        phase[:, 1, 5:23] = 2
        phase[:, :, 23:] = 3
        phase = phase.ravel()
        seen = np.arange(len(phase)) % 64 >= 14
        y = (phase == 1).astype(float)
        p = np.full(len(y), 0.5)
        mass = np.stack([p, p, p, p], 1)
        d = s.partition(mass, y, phase, seen, {"base": (p, p)})
        self.assertAlmostEqual(d["floor"], 0.125)
        self.assertAlmostEqual(d["scores"]["base"]["revealed"], 0.125)
        self.assertAlmostEqual(d["fraction"], 0.5)
        self.assertEqual(d["windows"]["base"]["early"]["n"], 512)
        w = p.copy()
        w[5] = 1
        with self.assertRaises(AssertionError):
            s.partition(mass, y, phase, seen, {"bad": (p, w)})
