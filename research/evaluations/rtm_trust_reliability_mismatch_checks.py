"""Verify the matched fault generator and its observational limits."""

import unittest

import numpy as np
import rtm_trust_reliability_mismatch_score as score

trial = score.trial


class MismatchChecks(unittest.TestCase):
    def test_positions(self):
        donor, mask = trial.plan()
        np.testing.assert_array_equal(donor // 16, np.arange(256) // 16)
        self.assertTrue((donor != np.arange(256)).all())
        self.assertTrue(np.isin(mask.argmax(1), np.arange(4, 36)).all())
        self.assertTrue(np.isin(mask.sum(1), np.arange(8, 21)).all())
        np.testing.assert_array_equal(np.diff(mask, axis=1).sum(1), 2)

    def test_same_pair_of_inputs_is_indistinguishable(self):
        s = np.array([[0.0, 0.1, 0.3, 0.4, 0.8]])
        u = np.array([[0.0, 0.15, 0.25, 0.3, 0.7]])
        a = trial.weights(s, u, 0.05, 0.4)
        b = trial.weights(-s, -u, 0.05, 0.4)
        np.testing.assert_array_equal(a, b)
        s[:, -1] *= -1
        np.testing.assert_array_equal(trial.weights(s, u, 0.05, 0.4)[:, :-1], a[:, :-1])

    def test_shared_and_signal(self):
        generator = np.random.default_rng(166402)
        z = generator.random((64, 64, 4, 2))
        z /= z.sum((2, 3), keepdims=True)
        donor, mask = trial.plan()
        s = generator.uniform(-0.05, 0.05, size=(64, 64))
        p, w = trial.apply_fault(z, s, s, 1e-6, 0.01, donor[:64], mask[:64])
        row = score.metrics(p, w, mask[:64], np.zeros_like(s), np.ones((3, 64)))
        self.assertEqual(row["signal"]["methods"]["proxy"]["distance"]["gain"], 0)
        self.assertGreater(row["shared"]["methods"]["proxy"]["distance"]["gain"], 0)
        self.assertEqual(row["shared"]["methods"]["received"]["residual"]["gain"], 0)
