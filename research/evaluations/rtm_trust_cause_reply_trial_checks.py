"""Regression tests for the independent correction study."""

import unittest

import numpy as np
import rtm_trust_cause_reply_trial as trial

seal = trial.seal


class FreshCorrection(unittest.TestCase):
    def test_manifest(self):
        names = [f.name for f in seal.paths()]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("rtm_trust_cause_reply_trial.py", names)
        self.assertTrue(all(p.exists() for p in seal.paths() if p.suffix == ".py"))
        self.assertFalse(
            any(seal.target(v) in seal.paths() for v in trial.panel.VERSIONS)
        )
        self.assertEqual(
            len(trial.grade.prev.previous.old.earlier.score.draws()), 50000
        )

    def test_integration(self):
        n = np.array([0, 0, 2, 7])
        seen = np.array([0, 1, 1, 1], bool)
        q = np.array([[0.0, 0.65, 0.5, 0.8], [0.0, 0.35, 0.5, 0.2]])
        z = np.zeros((3, 4, 4, 2))
        z[:, :, 0, 1] = [
            [0.5, 0.7, 0.3, 0.9],
            [0.5, 0.1, 0.7, 0.1],
            [0.5, 0.49, 0.5, 0.74],
        ]
        z[:, :, 0, 0] = 1 - z[:, :, 0, 1]
        s = np.zeros((len(seal.run.fit.ARMS), 2, 4))
        fixed, p = seal.forecast(n, seen, q, z, s, np.zeros((3, 2, 4)))
        np.testing.assert_allclose(p["internal"], p["updated"])
        np.testing.assert_allclose(p["updated"][:, :, 0], 0.5)
        np.testing.assert_allclose(p["updated"][:, 0, :2], p["fixed"][:, 0, :2])
        self.assertLess(p["updated"][0, 0, -1], 1)
        self.assertGreater(p["updated"][0, 0, -1], p["updated"][0, 7, -1])
        for r in trial.grade.RATES:
            losses = trial.grade.losses(fixed, p, n, np.array([1, 0, 1, 0]), r)
            np.testing.assert_allclose(losses["internal"], losses["updated"])
            self.assertAlmostEqual(losses["updated"][0], 0.25)
