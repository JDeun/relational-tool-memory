"""Synthetic checks for the latent reliability replay."""

import unittest

import numpy as np
import rtm_repair_dispatch_verify as probe
import rtm_repair_slottrust_verify as audit


class SlotTrustVerification(unittest.TestCase):
    def setUp(self):
        self.flip = np.zeros((17, 21))
        self.side = np.arange(48) % 2
        self.choice = np.ones(audit.PANEL, dtype=np.int8)

    def test_requested_raw_sign_and_record_damage(self):
        for raw, signs in enumerate(probe.STATES):
            self.choice[..., raw, :, :, :] = np.array(signs)[self.side]
        rate = audit.expected(self.flip, self.choice, self.side)
        for mode, want in enumerate((0.7125, 0.5875, 0.7125)):
            np.testing.assert_allclose(rate[..., mode, :], want, rtol=0, atol=1e-13)
        self.assertTrue(audit.verify(self.flip, self.choice, self.side, rate)["passed"])
        rate[0, 1, 0, 0, 0, 2, -1] += 0.00001
        with self.assertRaises(ValueError):
            audit.verify(self.flip, self.choice, self.side, rate)

    def test_override_marginal_matches_prior_ledger(self):
        # Asymmetric probabilities distinguish old and new history directions.
        rng = np.random.default_rng(6918)
        self.flip[:] = rng.random((17, 21))
        self.flip[:, 10] = 0
        mass = audit.joint_mass(self.flip)
        merged = np.zeros((2, 3, 3, 4, 4))
        for strong, raw, change in np.ndindex(2, 4, 2):
            post = raw ^ (change << strong)
            merged[strong, :, :, :, post] += 2 * mass[:, :, :, strong, raw, change].sum(
                -1
            )
        reference = probe.transitions(self.flip)[:, :, [0, 2, 3]]
        np.testing.assert_allclose(merged, reference, rtol=0, atol=1e-13)

    def test_count_dependent_reader_and_role(self):
        for s, raw in np.ndindex(2, 4):
            self.choice[..., s, raw, :, 10, :] = probe.STATES[raw][s]
        rate = audit.expected(self.flip, self.choice, self.side)
        p = float(probe.history(probe.joint(0, 0), 20)[10])
        np.testing.assert_allclose(
            rate[..., 1, :, :], 0.5 + 0.15 * p, rtol=0, atol=1e-13
        )

    def test_reject_bad_inputs(self):
        self.flip[2, 10] = 1.0
        with self.assertRaises(ValueError):
            audit.joint_mass(self.flip)
        self.choice.flat[0] = 0
        with self.assertRaises(ValueError):
            audit.expected(np.zeros_like(self.flip), self.choice, self.side)
