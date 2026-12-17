"""Tests of non-target branching and randomized-policy loss averaging."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_carry_probe_policy_score as score

study = score.study


class ProbeChecks(unittest.TestCase):
    def test_target_blocked_before_any_call(self):
        source = SimpleNamespace(
            surveys=[(0, 0, 1, None)], requests={0: ("id", None, 0)}
        )
        for point in (1, 0, -1, 4):
            with self.assertRaises(AssertionError):
                study.raw.acquire(source, 0, point, {})

    def test_noise_inversion(self):
        law = (
            np.random.default_rng(163301)
            .dirichlet(np.ones(12), size=32)
            .reshape(32, 2, 3, 2)
        )
        law[0, 0, 0, 1] = 0
        original = 0.99 * law + 0.01 * law[:, ::-1]
        z = study.rechannel(original, 0.05)
        np.testing.assert_allclose(
            z, 0.95 * law + 0.05 * law[:, ::-1], atol=1e-13, rtol=0
        )
        bits = np.arange(32) % 2
        picked = law[np.arange(32), bits]
        np.testing.assert_allclose(
            study.choose(law, bits),
            picked / picked.sum((-1, -2), keepdims=True),
            rtol=0,
            atol=1e-14,
        )

    def test_tied_options_are_single_queries(self):
        actions = np.array([[[[0.5, 0.5, 0.0]]]])
        y = np.ones((1, 1))
        p = np.array([[[[0.0, 1.0, 1.0]]]])
        loss = score.losses(p, y, actions).item()
        self.assertEqual(loss, 0.5)
        self.assertNotEqual(loss, 0.25)
