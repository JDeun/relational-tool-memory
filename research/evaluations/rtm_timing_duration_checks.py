"""Censored duration mixtures must preserve the old filter and ignore future checks."""

import unittest

import numpy as np
import rtm_carry_state_checks as base
import rtm_timing_duration as trial


class Duration(unittest.TestCase):
    def test_mass(self):
        weights, parts = trial.components()
        np.testing.assert_allclose(parts.sum(1), 1)
        self.assertGreater(parts[-1, -1], 0)
        np.testing.assert_allclose(
            (weights @ parts)[:-1],
            trial.state.factors.age.baseline(64)[1],
            atol=1e-15,
            rtol=0,
        )
        all_w = np.vstack([weights, np.eye(4)])
        h = trial.hazards(all_w)
        survival = np.cumprod(np.column_stack([np.ones(5), 1 - h]), 1)
        np.testing.assert_allclose(
            survival[:, :-1] * h, (all_w @ parts)[:, :-1], atol=1e-14
        )
        np.testing.assert_allclose(survival[:, -1], (all_w @ parts)[:, -1], atol=1e-14)

    def test_future_and_fixed(self):
        data = base.inputs(4, 64)[-2]
        starts = np.stack([trial.prior.components()[0], np.ones(9) / 9])
        self.assertLess(trial.evidence(data, starts)[1], 1e-10)
        w = np.array([[0.2, 0.4, 0.3, 0.1], [0.6, 0.2, 0.1, 0.1]])
        p, log = trial.run(data, starts, w)
        changed = [v.copy() for v in data]
        changed[-1][30:] = 1 - changed[-1][30:] * 0.9
        after, ell = trial.run(changed, starts, w)
        np.testing.assert_array_equal(p[:, :30], after[:, :30])
        np.testing.assert_array_equal(log[:, :30], ell[:, :30])
        self.assertGreater(abs(log - ell).max(), 1e-5)
        for j in range(2):
            values, likelihood = trial.run(
                data, np.repeat(starts[j : j + 1], 4, axis=0), np.eye(4)
            )
            a, z = trial.mixture(values, likelihood, w[j])
            np.testing.assert_allclose(a, p[j], atol=1e-12)
            np.testing.assert_allclose(z, log[j], atol=1e-12)

    def test_uninformative(self):
        w, _ = trial.learn(np.zeros((128, 4)))
        np.testing.assert_allclose(w, trial.components()[0], atol=1e-12, rtol=0)
        fit, h = trial.learn(np.tile([0, -12, -12, -12], (128, 1)))
        self.assertTrue(np.all(np.diff(h) >= -1e-10))
        self.assertGreater(fit[0], 0.8)
