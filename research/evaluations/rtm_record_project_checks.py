"""Check shared-prefix supervision and reversible discount application."""

import unittest

import numpy as np
import rtm_record_project as project
import rtm_record_return_internal as internal
import rtm_record_return_transfer_score as transfer


class ProjectionChecks(unittest.TestCase):
    def test_projection_direction_and_zero(self):
        p = np.array([0.1, 0.9, 0.5, 0.1])
        v = np.array([0.3, 0.7, 0.5, 0.3])
        q = np.full(4, 0.125)
        np.testing.assert_allclose(
            project.project(p, v, q, np.array([0.9, 1, 1, 0.2])), [0, 1, 0.125, 0.5]
        )

    def test_shared_teacher_is_not_mean_of_individual_discounts(self):
        u, v, q = np.full(2, 0.1), np.full(2, 0.4), np.full(2, 0.2)
        y = np.array([0.0, 1.0])
        self.assertAlmostEqual(project.project(u, v, q, y).mean(), 0.5)
        np.testing.assert_array_equal(project.project(u, v, q, y.mean()), np.zeros(2))

    def test_recovered_means_use_again(self):
        v, u = np.array([0.3, 0.8]), np.array([0.8, 0.1])
        a = np.full(2, 0.6)
        p, actual = internal.apply(v, u, a, np.array([1.0, 0.0]))
        np.testing.assert_allclose(actual, [0, 0.6])
        np.testing.assert_allclose(p, [0.3, 0.38])

    def test_transfer_perfect_returns(self):
        increasing = np.arange(64)[None, None, :] >= np.arange(8)[None, :, None] + 10
        truth = np.broadcast_to(increasing, (4, 8, 64))
        demo = transfer.identify(
            {"calibrated": truth.astype(float), "constant": np.full(truth.shape, 0.5)},
            truth,
        )
        self.assertEqual(demo["rank"]["auc"], 1.0)
        self.assertTrue(demo["pass"])
        self.assertEqual(demo["brier"]["calibrated"], 0)
