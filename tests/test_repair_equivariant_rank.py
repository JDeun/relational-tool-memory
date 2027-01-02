"""Independent value-ranking tests on small symmetric records."""

import itertools
import unittest

import numpy as np
import rtm_repair_equivariant_oracle as oracle
import rtm_repair_equivariant_rank as rank
from test_repair_recheck_reference import reference


class InspectionRankTest(unittest.TestCase):
    def test_uniform_ties_budget_extremes_and_signs(self):
        vals = np.tile([[[[4.0, 1.0, 1.0, -2.0]]]], (4, 1, 1, 1))
        w = rank.top(vals, np.array([[0], [0.375], [0.5], [1.0]]))
        np.testing.assert_allclose(
            w[:, 0, 0], [[0] * 4, [1, 0.25, 0.25, 0], [1, 0.5, 0.5, 0], [1] * 4]
        )
        for bad in (-0.01, 1.01, np.nan):
            with self.assertRaises(ValueError):
                rank.top(vals, np.full((4, 1), bad))

    def test_proxy_uses_opposite_margin_and_correct_source(self):
        seen = np.array([[[[0.8, 0.4], [0.8, -0.4], [-0.8, 0.4], [-0.8, -0.4]]]])
        gain, strong, first = rank.proxy(np.array([0.5, 0.1]), seen)
        np.testing.assert_allclose(strong[:, 0, 0, 0], [0.4, 0.36])
        np.testing.assert_allclose(
            gain[:, 0, 0], [[0.6, 0.2, 0.2, 0.6], [0.44, 0.28, 0.28, 0.44]]
        )
        self.assertTrue(first[0, ..., 0].all())
        self.assertTrue(first[1, ..., 1].all())

    def test_exhaustive_optimum_at_fixed_source_even_with_harmful_checks(self):
        cond = np.array([[[[0.8, 0.4], [0.8, -0.4], [-0.8, 0.4], [-0.8, -0.4]]]])
        sign = np.array([[[[1, 1, -1, -1]]]])
        target = np.array([0])
        edge = cond[None, ..., 0]
        source = np.zeros((*sign.shape, 2), bool)
        source[..., 0] = True
        all_checks = []
        for subset in itertools.combinations(range(4), 2):
            w = np.zeros_like(source, dtype=float)
            w[..., list(subset), 0] = 1.0
            all_checks.append(w)
        for decisions in (sign, -sign, np.array([[[[1, -1, -1, 1]]]])):
            measured, upper, base = oracle.ceiling(
                decisions, edge, source, np.array([[0.5]]), np.array(all_checks)
            )

            def independent(w, decisions=decisions):
                return reference(
                    decisions,
                    np.zeros((2, 1), int),
                    np.array([[True], [False]]),
                    target,
                    cond,
                    w,
                    0.4,
                )[0, 0]

            scores = [independent(i) for i in all_checks]
            np.testing.assert_allclose(scores, measured[:, 0], atol=1e-12, rtol=0)
            self.assertAlmostEqual(upper[0], max(scores))
            self.assertAlmostEqual(
                base[0], independent(np.zeros_like(source, dtype=float))
            )


if __name__ == "__main__":
    unittest.main()
