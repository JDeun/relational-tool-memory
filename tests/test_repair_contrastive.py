"""Independent score ordering and paired regression invariants."""

import unittest

import numpy as np
import rtm_repair_contrastive_verify as verify

diag = verify.diag
b = verify.b
fit = diag.fit


class ContrastiveTests(unittest.TestCase):
    def test_cutoff_never_separates_tied_tickets(self):
        x = np.ones((2, 48))
        ordinary = np.zeros(24)
        np.testing.assert_allclose(b.limits(x, ordinary), [0, 0, 0, 0, 0, 0.5, 0.5])
        for seed in range(6):
            rng = np.random.default_rng(seed)
            x = rng.integers(-2, 3, (2, 48))
            for gen in (np.array([]), rng.integers(-1, 2, 24)):
                np.testing.assert_allclose(
                    b.limits(x, gen), verify.sweep(x, gen), atol=1e-14, rtol=0
                )

    def test_ordinary_risk_can_erase_perfect_ticket_split(self):
        x = np.array([[1.0] * 48, [-1.0] * 48])
        self.assertEqual(b.limits(x, np.zeros(24))[4], 1.0)
        np.testing.assert_allclose(b.limits(x, np.ones(24)), [48, 48, 0, 0, 0, 1, 1])

    def test_ridge_reconstructed_with_intercept(self):
        rng = np.random.default_rng(650)
        data = [rng.normal(size=(118, 19)) for _ in range(3)]
        ix = rng.permutation(96).reshape(2, 48)
        score, _ = fit.solve(data, ix)
        x = b.p.center(data, np.arange(96))
        y = np.ones(96)
        y[ix[1]] = -1
        ordinary = b.p.probe.predict(x, b.p.probe.fit(x[:96], y))
        np.testing.assert_allclose(score[1], ordinary, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            fit.solve(data, ix[::-1])[0], -score, atol=1e-12, rtol=0
        )

    def test_oof_reversing_excluded_pairs_does_not_change_prediction(self):
        rng = np.random.default_rng(651)
        parts = [rng.normal(size=(112, 8))]
        ix = np.arange(96).reshape(2, 48)
        fold = np.repeat(np.arange(12), 4)
        pred = diag.crossfit(parts, ix, fold)
        ix[:, :4] = ix[::-1, :4].copy()
        alt = diag.crossfit(parts, ix, fold)
        np.testing.assert_allclose(pred[:, :, :4], alt[:, ::-1, :4], atol=1e-12, rtol=0)
