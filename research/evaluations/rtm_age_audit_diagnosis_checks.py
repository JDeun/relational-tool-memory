"""State probabilities and scoring must use the right conditional denominator."""

import unittest

import numpy as np
import rtm_age_audit_diagnosis_score as testbed
import torch


class DiagnosisChecks(unittest.TestCase):
    def test_active_denominator(self):
        z = torch.zeros(1, 2, 2, 4, 2, dtype=torch.float64)
        z[0, 0, 0, 2, 1] = 0.5
        z[0, 0, 0, 0, 0] = 0.5
        z[0, 0, 1, 1, 1] = 1
        z[0, 1, :, 3, 0] = 1
        q = torch.full((1, 2, 2), 0.5, dtype=z.dtype)
        p, mass, fault = testbed.trial.recover(z, q, torch.zeros_like(q))
        np.testing.assert_allclose(p[0, 0], 0.75)
        np.testing.assert_allclose(fault[0, 0], 1 / 3)
        np.testing.assert_allclose(fault[0, 1], 0.5)
        np.testing.assert_allclose(mass.sum(-1), 1)

    def test_recovery_classes(self):
        phase = np.arange(5)[None, :]
        mass = np.repeat(np.eye(4)[np.minimum(phase, 3)][:, :, None, :], 2, axis=2)
        fault = np.repeat((phase == 2)[:, :, None], 2, axis=2).astype(float)
        p = np.zeros_like(fault)
        loss = testbed.losses(mass, fault, p, phase, np.ones_like(phase))
        np.testing.assert_array_equal(loss["four"], 0)
        np.testing.assert_array_equal(loss["cause"], 0)
        np.testing.assert_array_equal(loss["tool"], 1)
