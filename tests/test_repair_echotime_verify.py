"""Synthetic checks of observable moments and the one-intervention game."""

import unittest

import numpy as np
import rtm_repair_echotime_verify as audit


def constant():
    index = np.zeros(audit.SHAPE, dtype=int)
    ok = np.zeros((1, 4, 23))
    ok[:, :, 0] = 1
    prior = np.full((1, 4, 8), 1 / 8)
    prior[:, 0] = np.eye(8)[-1]
    signed = np.broadcast_to(ok[..., None, None], (1, 4, 23, 8, 2)).copy()
    return {
        "belief": np.array([0.0]),
        "index": index,
        "mass": ok,
        "signed": signed,
        "prior": prior,
        "value": np.full((1, 4), 0.825),
    }


class EchoTiming(unittest.TestCase):
    def test_archive_and_late_probe_switch_boundaries(self):
        mu, x = audit.moments()
        np.testing.assert_allclose(mu, [0.65, -1 / 6])
        # Archived cache manipulation at the initial step. Switching after
        # that step changes the sign of the between-cause covariance.
        np.testing.assert_allclose(x[1, 0, 1, 0], 13 / 42)
        np.testing.assert_allclose(x[1, 0, 1, 1:], -19 / 42)
        np.testing.assert_allclose(x[1, 7, 1], 13 / 42)
        # A B probe at step six is unobserved before step six. Only a
        # switch between probe and target reverses its covariance.
        np.testing.assert_allclose(x[1, :, 18, :5], 0)
        np.testing.assert_allclose(x[1, :, 18, 5], 0.5)
        np.testing.assert_allclose(x[1, :5, 18, 6:], 17 / 72)
        np.testing.assert_allclose(x[1, 5, 18, 6:], -5 / 24)
        np.testing.assert_allclose(x[1, 6, 18, 6:], [17 / 72, -5 / 24])

    def test_feasible_signals_and_early_restriction(self):
        p = constant()
        weak = np.zeros(audit.SHAPE)
        audit.validate(weak, p)
        p["mass"][0, 3, [0, 9]] = [0, 1]
        p["signed"][0, 3, 0] = 0
        p["signed"][0, 3, 9] = 1
        audit.validate(weak, p)
        p["signed"][0, 3, 9, 0, 1] = -1
        with self.assertRaises(ValueError):
            audit.validate(weak, p)
        p["signed"][0, 3, 9, 0, 1] = 1
        p["mass"][0, 2] = p["mass"][0, 3]
        p["signed"][0, 2] = p["signed"][0, 3]
        with self.assertRaises(ValueError):
            audit.validate(weak, p)

    def test_constant_policy_checks_true_target_and_guarantee(self):
        p = constant()
        weak = np.zeros(audit.SHAPE)
        side = np.arange(64) % 2
        rate = np.empty((*audit.SHAPE, 4, 8))
        for s in range(2):
            rate[:, :, :, s] = np.where(side == s, 0.825, 5 / 12)[:, None, None]
        score = {"side": side, "rate": rate}
        out = audit.verify(weak, side, p, score)
        self.assertLess(out["maxGap"], 1e-12)
        self.assertEqual(out["checked"], rate.size)
        rate.flat[-1] += 0.01
        with self.assertRaises(ValueError):
            audit.verify(weak, side, p, score)
        rate.flat[-1] -= 0.01
        p["value"][0, 3] += 0.01
        with self.assertRaises(ValueError):
            audit.verify(weak, side, p, score)
        p["index"].flat[-1] = -1
        with self.assertRaises(ValueError):
            audit.validate(weak, p)

    def test_nontrivial_beliefs_and_suboptimal_answers(self):
        import rtm_repair_echotime_policy as timing

        weak = np.random.default_rng(6932).choice(
            [0.0, 0.3, 0.5, 0.8, 0.9, 1.0], size=audit.SHAPE
        )
        p = timing.forecast(weak, timing.coefficients(audit.echo.analytic()))
        audit.validate(weak, p)
        _, lower, _, gap = audit.certificate(p)
        np.testing.assert_allclose(lower, p["value"], atol=1e-12, rtol=0)
        self.assertLess(abs(gap).max(), 1e-10)
        self.assertGreaterEqual((lower[:, 3] - lower[:, 2]).min(), -1e-10)
        p["signed"][:, 3] = 0
        self.assertGreater(audit.certificate(p)[-1][:, 3].max(), 0.1)
