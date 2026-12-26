"""Verify prequential scoring, removal, chronology and exclusion of fresh events."""

import unittest

import numpy as np
import rtm_trust_reliability as trial


class ReliabilityChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(165801)
        z = rng.uniform(size=(3, 9, 4, 2))
        self.z = z / z.sum((2, 3), keepdims=True)
        self.s = rng.uniform(-0.1, 0.1, size=(3, 9))
        self.s[:, 0] = 0
        self.q = rng.uniform(size=(3, 9))

    def test_prequential_ratio(self):
        # Observe a bit with conditional likelihoods 1/4 and 3/4.
        p = self.z[:, 1, 1:].sum((1, 2))
        self.q[:, 2] = 3 * p / (1 + 2 * p)
        _, w, _ = trial.audit(self.z, self.q, self.s)
        odds = (
            np.exp(16 * self.s[:, 1, None] * [1, 0, -1]) * p[:, None] / (1 - p[:, None])
        )
        likelihood = (0.25 + 0.75 * odds) / (1 + odds)
        posterior = trial.START * likelihood
        posterior /= posterior.sum(1, keepdims=True)
        np.testing.assert_allclose(
            w[:, 2], 15 / 16 * posterior + trial.START / 16, atol=1e-12, rtol=0
        )

    def test_no_self_validation(self):
        original, w, _ = trial.audit(self.z, self.q, self.s)
        self.s[:, 4:] *= -1
        self.z[:, 5:] = self.z[:, 5:, ::-1].copy()
        self.q[:, 5:] = 1 - self.q[:, 5:]
        other, v, _ = trial.audit(self.z, self.q, self.s)
        np.testing.assert_array_equal(v[:, :5], w[:, :5])
        for mode in trial.MODES:
            np.testing.assert_array_equal(original[mode][:, :4], other[mode][:, :4])

    def test_equal_likelihood_and_removal(self):
        self.q[:, 1:] = self.z[:, :-1, 1:].sum((2, 3))
        out, w, _ = trial.audit(self.z, self.q, self.s)
        np.testing.assert_allclose(w, np.broadcast_to(trial.START, w.shape))
        for a in out.values():
            np.testing.assert_allclose(a, out["constant"])
        empty, _, _ = trial.audit(self.z, self.q, 0 * self.s)
        for a in empty.values():
            np.testing.assert_allclose(a, self.z[..., 1].sum(-1))

    def test_new_transition_excluded(self):
        first = np.array([0.5, 0.5])
        row = (np.ones((2, 2)) * 0.5, np.ones((2, 2)) * 0.5, 0, 1)
        h = np.full((2, 8), 0.25)
        z, q = trial.previous((first, first, [row] * 8, 0.05), {}, h)
        np.testing.assert_allclose(q[1:], 1 - z[:-1, 0].sum(1), atol=1e-12)
        self.assertEqual(q[1], 0)
        self.assertGreater(z[1, 1:].sum(), 0)

    def test_ties_rejected(self):
        import rtm_trust_reliability_score as scorer

        zeros = np.zeros((4, 32, 64))
        readers = list(trial.seal.MODELS) + list(trial.mix.bounds.REFERENCE)
        arms = {}
        for base in ("D", "M", "H"):
            arms[base] = zeros
            for m in readers:
                arms[base + "_" + m] = zeros
        for m in readers:
            for mode in trial.MODES:
                arms[m + "_" + mode] = zeros
        ref = {
            "brier": {
                k: 0
                for k in list(map(str, range(17)))
                + [k for k in arms if k in ("D", "M", "H") or "_time_" in k]
            },
            "rows": {},
        }
        item = {
            "matched": [True, False] * 16,
            "predictions": {str(i): zeros[0] for i in range(17)},
            "data": {"novel": [True] * 32},
        }
        weights = {m: np.broadcast_to(trial.START, (*zeros.shape, 3)) for m in readers}
        phases = zeros.copy()
        phases[:, :16, :4] = np.arange(1, 5)
        result = scorer.evaluate(
            [item] * 4, zeros, phases, arms, weights, ref, np.ones((2, 64))
        )
        for m in trial.seal.MODELS:
            self.assertFalse(result["rows"][m]["pass"])
            self.assertEqual(len(result["rows"][m]["vs"]), 49)
