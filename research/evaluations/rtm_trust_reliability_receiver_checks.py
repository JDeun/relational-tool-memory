"""Receiver-side inputs are local and the negative control swaps only the verifier."""

import unittest

import numpy as np
import rtm_trust_reliability_receiver_score as score

trial = score.trial


class ReceiverChecks(unittest.TestCase):
    def test_causal_encoding(self):
        rng = np.random.default_rng(166601)
        z = rng.random((4, 64, 4, 2))
        z[:, 0, 1:] = 0  # No event can precede the first observation.
        z /= z.sum((2, 3), keepdims=True)
        f = np.linspace(0, 0.25, 64)
        x = trial.duration(z, f)
        z[:, 32:] = z[::-1, 32:].copy()
        v = trial.duration(z, f)
        np.testing.assert_array_equal(v[:, :32], x[:, :32])
        np.testing.assert_array_equal(v[:, 32:], x[::-1, 32:])
        np.testing.assert_allclose(x[..., :8].sum(-1), 0.5)

    def test_misrouted_input(self):
        rng = np.random.default_rng(166602)
        z = rng.random((64, 64, 4, 2))
        z /= z.sum((2, 3), keepdims=True)
        donor, mask = trial.sender.plan()
        s = rng.uniform(-0.05, 0.05, size=(64, 64))
        p, _ = trial.sender.apply_fault(z, s, s, 0.000001, 0.01, donor[:64], mask[:64])
        y = np.zeros_like(s)
        result = score.compare_paths(
            p, p, y, mask[:64], np.ones((5, 64)), z[..., 1].sum(-1)
        )
        self.assertEqual(result["proxy"]["distance"]["gain"], 0)
        self.assertGreater(result["donorD"]["distance"]["gain"], 0)
        self.assertEqual(result["receiver"]["vsReceiver"]["gain"], 0)
        self.assertEqual(result["oldShared"], result["donorD"])
        self.assertEqual(result["oldSignalOnly"], result["receiver"])
        p[2, 3, 1, 1] += 1
        with self.assertRaises(AssertionError):
            score.compare_paths(
                p, np.zeros_like(p), y, mask[:64], np.ones((5, 64)), z[..., 1].sum(-1)
            )
