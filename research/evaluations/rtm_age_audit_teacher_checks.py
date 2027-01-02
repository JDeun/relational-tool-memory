"""Check privileged train-only targets and the two delivery weights."""

import unittest

import numpy as np
import rtm_age_audit_teacher as study
import torch


class TeacherChecks(unittest.TestCase):
    def test_timing(self):
        z = np.zeros((1, 5, 2, 4, 2))
        z[..., 1, 0] = 0.5
        z[..., 2, 1] = 0.5
        y = np.array([[0, 1, 0, 0, 1]])
        result = study.soften(z, np.full((1, 5, 2), 0.5), y, np.arange(5)[None, :])
        np.testing.assert_array_equal(result[0, :, 0], [0, 0.5, 0.5, 0, 1])
        np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])

    def test_branch_order(self):
        z = np.zeros((1, 1, 2, 4, 2))
        z[0, 0, 0, 1, 0] = z[0, 0, 0, 2, 1] = 0.5
        z[0, 0, 1, 1, 1] = z[0, 0, 1, 2, 0] = 0.5
        pred = study.soften(z, np.ones((1, 1, 2)), np.zeros((1, 1)), np.full((1, 1), 2))
        np.testing.assert_array_equal(pred, [[[0.5, 0]]])

    def test_objective(self):
        pred = torch.tensor([[0.0, 1.0], [0.5, 0.0]])
        bits = torch.tensor([0, 1])
        truth = torch.tensor([0.0, 0.5])
        old = study.train.objective(pred, truth, bits)
        self.assertEqual(
            old, study.train.objective(pred, truth[:, None].expand_as(pred), bits)
        )
        self.assertEqual(study.train.objective(pred, pred, bits), 0)
        self.assertEqual(
            study.train.objective(pred, torch.zeros_like(pred), bits), 1.25 / 32
        )
