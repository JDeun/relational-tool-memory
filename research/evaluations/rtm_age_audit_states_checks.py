"""Causality, marginalization and phase diagnostics for R1554-55."""

import unittest

import numpy as np
import rtm_age_audit_states_score as study


class PhaseChecks(unittest.TestCase):
    def test_prefix(self):
        rng = np.random.default_rng(155401)
        rows = [
            (rng.uniform(0.05, 0.5, (2, 4)), rng.uniform(0.05, 0.5, (2, 4)), 0, i % 2)
            for i in range(12)
        ]
        prior = np.array([0.4, 0.6])
        ledger = {i: i % 2 for i in range(8)}
        h = np.full((1, 2, 12), 0.15)

        def state(seq, bit):
            return study.state.state((prior, prior, seq, ledger, h), 4, bit)

        z, l = state(rows, 0)
        other, log = state(rows, 1)
        np.testing.assert_array_equal(z[:4], other[:4])
        np.testing.assert_array_equal(l[:4], log[:4])
        altered, _ = state(rows[:7] + rows[7:][::-1], 0)
        np.testing.assert_array_equal(z[:7], altered[:7])
        self.assertGreater(abs(z[7:] - altered[7:]).max(), 1e-5)
        np.testing.assert_allclose(z.sum((1, 2)), 1, atol=1e-12)

    def test_mixture(self):
        rng = np.random.default_rng(155402)
        joint = rng.dirichlet(np.ones(16), size=32).reshape(32, 2, 4, 2)
        pi = joint.sum((-1, -2))
        conditional = joint / pi[..., None, None]
        noisy = np.einsum("br,tbij->trij", np.array([[15, 1], [1, 15]]), joint)
        np.testing.assert_allclose(
            study.state.mix(conditional, pi),
            noisy / noisy.sum((-1, -2), keepdims=True),
            rtol=0,
            atol=1e-14,
        )

    def test_boundaries(self):
        a = np.array([[0.099, 0.099, 0.1, 0.5]])
        r = np.array([[0.5, 0.49, 0.6, 0.1]])
        masks = study.partition(a, r)
        np.testing.assert_array_equal(np.stack(list(masks.values()))[:, 0], np.eye(4))
        np.testing.assert_array_equal(study.gates(a, r)["threshold"], [[0, 0, 0, 1]])
        out = study.breakdown(
            a,
            r,
            np.ones_like(a, bool),
            np.full_like(a, 3),
            {"ungated": a[..., None], "off": r[..., None]},
            np.ones_like(a),
        )
        self.assertEqual(out["returnedRule"]["quiet"]["n"], 2)
        self.assertIsNone(out["returnedInspection"]["all"]["meanExcess"])
