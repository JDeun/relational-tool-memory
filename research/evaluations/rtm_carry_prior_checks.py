"""R1107. Marginal likelihood, filtering order and grouped frequency estimation."""

import unittest

import numpy as np
import rtm_carry_prior as fit
import rtm_carry_state_checks as dense
import rtm_carry_timing as timing


class ObservationPriorChecks(unittest.TestCase):
    def test_recombine(self):
        *_, row, _ = dense.inputs(7, 64)
        _, error = fit.check(row)
        self.assertLess(error, 1e-10)
        weights = np.random.default_rng(1107).dirichlet(np.ones(9))
        each, ell = fit.run(row, np.eye(9))
        mass = weights[:, None] * np.exp(ell - ell.max(0))
        expected = np.einsum("it,itcy->tcy", mass / mass.sum(0), each)
        observed, log = fit.run(row, weights[None])
        np.testing.assert_allclose(observed[0], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            log[0], np.log(mass.sum(0)) + ell.max(0), atol=1e-12, rtol=0
        )
        other = [x.copy() for x in row]
        other[3][31:] *= 0.5
        other[4][31:] *= 0.5
        future, prob = fit.run(other, weights[None])
        np.testing.assert_array_equal(future[:, :31], observed[:, :31])
        np.testing.assert_array_equal(prob[:, :31], log[:, :31])
        self.assertGreater(abs(prob - log).max(), 1)

    def test_conditional_transfer(self):
        base, _ = fit.components()
        rng = np.random.default_rng(1110)
        for weights in [base, rng.dirichlet(np.ones(9))]:
            changed = weights.copy()
            changed[0] *= 0.5
            changed[1::2] *= 2
            changed[2::2] *= 0.01
            changed /= changed.sum()
            ref = timing.transfer(weights)
            self.assertEqual(ref[0], base[0])
            np.testing.assert_allclose(
                timing.transfer(changed), ref, atol=1e-15, rtol=0
            )
            for i in (1, 2):
                self.assertAlmostEqual(sum(ref[i::2]), sum(base[i::2]), places=14)

    def test_expanded_panel(self):
        controls, locks = timing.study.evaluate.sensitivity()
        self.assertEqual(len(controls), 22)
        self.assertEqual(set(locks), {"1106", "1108", "1109", "1110"})
        self.assertIn("shape_prior_timing", controls)
        self.assertIn("shape_prior_joint", controls)
        self.assertFalse(any("legacy" in key for key in controls))

    def test_group_restriction(self):
        base, _ = fit.components()
        log = np.zeros((128, 9))
        for group in fit.GROUPS.values():
            p, _ = fit.estimate(log, group)
            np.testing.assert_allclose(p, base, atol=1e-12, rtol=0)
        log[:, 2] = 10
        for group in fit.GROUPS.values():
            p, history = fit.estimate(log, group)
            self.assertGreater(p[2], base[2])
            self.assertGreater(history[-1], history[0])
            for k in set(group):
                ratio = (p / base)[np.array(group) == k]
                np.testing.assert_allclose(ratio, ratio[0], atol=1e-12, rtol=0)
