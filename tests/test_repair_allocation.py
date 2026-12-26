"""Query matching, tie boundaries and resampling checks."""

import unittest

import numpy as np
import rtm_repair_allocation_uncertainty as audit


class AllocationTests(unittest.TestCase):
    def test_matched_every_ticket_and_population(self):
        signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        xy = (
            np.array([[[[0.4, 0.7]], [[0.9, 0.2]]], [[[0.6, 0.3]], [[0.1, 0.8]]]])
            * signs
        )
        q = np.array([0.25, 0.5, 1.0])
        old, _ = audit.run.prev.policy.targets(q, xy, np.array([0, 1, 2]))
        z = audit.p.allocate(old)
        cost = z.sum(-1).mean((-1, -2))
        np.testing.assert_allclose(cost, np.broadcast_to(cost[0], cost.shape))
        self.assertTrue((z >= 0).all() and (z.sum(-1) <= 1).all())
        np.testing.assert_allclose(z[2].sum(-1).mean(-1), z[0].sum(-1).mean(-1))
        self.assertTrue((z[2, ..., 0, :] >= z[0, ..., 0, :]).all())
        self.assertTrue((z[2, ..., 1, :] <= z[0, ..., 1, :]).all())

    def test_detect_unbalanced_or_sign_dependent_design(self):
        x = np.zeros((8, 2, 1, 5, 4, 2))
        with self.assertRaises(ValueError):
            audit.p.allocate(x)
        x[3, ..., :2, 0] = 1.0
        x[6, ..., 0] = 1.0
        x[0, ..., 1, 0] = 0.4
        with self.assertRaises(AssertionError):
            audit.p.allocate(x)

    def test_recalibrate_every_constant_after_block_deletion(self):
        p = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        c = np.array([0.2, 0.3, 0.7, -0.2, 0.9])
        a = np.array([-0.1, 0.1, 0.6, 0.4, -0.9])
        predictions = audit.jackknife(p, c, a)
        for i in range(5):
            keep = np.arange(5) != i
            rate = p[keep].mean()

            def check(x, keep=keep):
                return np.mean(
                    np.minimum(1, 2 * x) * c[keep] + np.maximum(0, 2 * x - 1) * a[keep]
                )

            expected = [
                np.mean((p * (c + a))[keep]),
                rate * np.mean((c + a)[keep]),
                check(p[keep]),
                check(rate),
            ]
            np.testing.assert_allclose(predictions[:, i], expected, atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            audit.removed(np.ones(1))
