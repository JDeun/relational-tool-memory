"""Synthetic minimax checks independent of any fitted model or trial."""

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_minimax as m


def law(mass, high):
    return np.column_stack((1 - np.asarray(high), high)) * np.asarray(mass)[:, None]


def joint(single, double):
    return np.concatenate(
        (
            np.repeat(single[:, None, :] / 12, 6, axis=1),
            np.repeat(double[:, None, :] / 8, 4, axis=1),
        ),
        axis=1,
    )


class Minimax(unittest.TestCase):
    def setUp(self):
        self.single = law([0.7, 0.2, 0.1], [0.95, 0.8, 0.3])
        self.double = law([0.1, 0.3, 0.6], [0.3, 0.1, 0.95])
        self.joint = joint(self.single, self.double)

    def test_dense_dual_curve_and_weak_duality(self):
        alpha, p, risks = m.prior(self.joint)
        steps = np.linspace(0, 1, 20001)
        x = steps[:, None, None]
        law_grid = x * self.single + (1 - x) * self.double
        # Binary Bayes risk for a row with class masses a,b is ab/(a+b).
        bayes = (law_grid.prod(2) / law_grid.sum(2)).sum(1)
        self.assertLess(abs(steps[bayes.argmax()] - alpha), 5e-5)
        self.assertTrue(0 < alpha < 1)
        self.assertAlmostEqual(risks[0], risks[1], places=13)
        self.assertLessEqual(bayes.max(), max(risks) + 1e-14)
        self.assertLess(max(risks) - bayes.max(), 1e-9)

        rng = np.random.default_rng(46)
        candidates = np.vstack((p, rng.random((1000, 3))))
        losses = (candidates[..., None] - np.arange(2)) ** 2
        values = np.einsum("nxy,gxy->ng", losses, [self.single, self.double])
        np.testing.assert_allclose(values[0], risks, rtol=0, atol=1e-14)
        self.assertTrue((values.max(1) >= max(risks) - 1e-14).all())
        self.assertTrue((values @ [alpha, 1 - alpha] >= max(risks) - 1e-14).all())

    def test_both_endpoint_maxima(self):
        hard = law([0.5, 0.5], [0.55, 0.45])
        easy = law([0.5, 0.5], [0.95, 0.05])
        for a, b, expected in ((hard, easy, 1.0), (easy, hard, 0.0)):
            alpha, p, risks = m.prior(joint(a, b))
            self.assertEqual(alpha, expected)
            np.testing.assert_allclose(p, [0.55, 0.45], atol=1e-14, rtol=0)
            self.assertAlmostEqual(max(risks), 0.2475)
            self.assertAlmostEqual(min(risks), 0.2075)

    def test_identical_laws_and_opposed_classes(self):
        alpha, p, risks = m.prior(joint(self.single, self.single))
        self.assertEqual(alpha, 0.5)
        np.testing.assert_allclose(p, [0.95, 0.8, 0.3])
        self.assertAlmostEqual(risks[0], risks[1])
        high = law([0.5, 0.5], [1, 0])
        low = law([0.5, 0.5], [0, 1])
        alpha, p, risks = m.prior(joint(high, low))
        self.assertEqual(alpha, 0.5)
        np.testing.assert_allclose(p, [0.5, 0.5])
        np.testing.assert_allclose(risks, [0.25, 0.25])

    def test_swapping_groups_complements_weight(self):
        alpha, p, loss = m.prior(self.joint)
        reverse, other, swapped = m.prior(joint(self.double, self.single))
        self.assertAlmostEqual(alpha + reverse, 1.0)
        np.testing.assert_allclose(other, p, atol=1e-14, rtol=0)
        np.testing.assert_allclose(swapped, loss[::-1], atol=1e-14, rtol=0)

    def test_reject_unbalanced_laws_and_missing_rows(self):
        missing = self.joint.copy()
        missing[1, :6] += missing[0, :6]
        missing[0, :6] = 0
        unbalanced = self.joint.copy()
        unbalanced[:, :6] *= 1.2
        unbalanced[:, 6:] *= 0.8
        for bad in (
            missing,
            unbalanced,
            self.joint[:, :-1],
            self.joint[..., 0],
            -self.joint,
            np.full_like(self.joint, np.nan),
        ):
            with self.assertRaises(ValueError):
                m.prior(bad)
