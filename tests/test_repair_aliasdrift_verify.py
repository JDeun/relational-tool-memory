"""Synthetic changes, collision handling and exact quantization edge cases."""

import unittest
from fractions import Fraction
from math import floor

import numpy as np
import rtm_repair_aliasdrift_verify as audit


class DriftAudit(unittest.TestCase):
    def test_rounding_and_last_step(self):
        policy = audit.solve(1)
        self.assertEqual(policy["next"][24, 0], 30)
        for i in range(401):
            p = Fraction(i, 400)
            bad = (9 + 116 * p) / 410
            match = p * Fraction(285, 410) / (1 - bad)
            mismatch = p * Fraction(125, 410) / bad
            for j, posterior in enumerate((p, match, mismatch)):
                prior = Fraction(1, 64) + Fraction(31, 32) * posterior
                expected = floor(400 * prior + Fraction(1, 2))
                self.assertEqual(policy["next"][i, j], expected)
            self.assertEqual(policy["buy"][0, i], bad > Fraction(2, 25))
            self.assertAlmostEqual(
                policy["value"][0, i], 0.18 * 0.08 + 0.82 * min(0.08, float(bad))
            )

    def test_bellman(self):
        policy = audit.solve(8)
        idle, good, bad = policy["next"].T
        e = (9 + 116 * np.arange(401) / 400) / 410
        for t in reversed(range(8)):
            after = policy["value"][t + 1]
            skip = e + after[idle]
            inspect = 0.08 + e * after[bad] + (1 - e) * after[good]
            np.testing.assert_array_equal(policy["buy"][t], inspect < skip - 1e-12)
            want = 0.18 * (0.08 + after[idle]) + 0.82 * np.minimum(skip, inspect)
            np.testing.assert_allclose(policy["value"][t], want, rtol=0, atol=1e-14)

    def test_collision_and_skip(self):
        transition = np.zeros((401, 3), int)
        transition[200] = [0, 0, 1]
        mask = np.zeros((4, 401), bool)
        mask[0, 200] = mask[1, 0] = True
        mask[2:, 0] = True
        wrong = np.array([[0.31, 0.2, 0.5, 0.1], [0.015, 0.11, 0.33, 0.002]])
        flow = audit.grid_flow({"next": transition, "buy": mask}, wrong)
        np.testing.assert_allclose(flow[:, 0], 1)
        np.testing.assert_allclose(flow[:, 1], 1 - wrong[:, 0])
        np.testing.assert_allclose(flow[:, 2:], 1)

    def test_boundaries(self):
        high = audit.schedules()
        for s in range(65):
            np.testing.assert_array_equal(high[0, s], np.arange(64) >= s)
            np.testing.assert_array_equal(high[1, s], np.arange(64) < s)
        np.testing.assert_array_equal(high[:, 0], high[::-1, -1])

    def test_vectorized_replay(self):
        rng = np.random.default_rng(70477)
        high = rng.random((2, 65, 64)) < 0.35
        # A random count table with synthetic high/low sequences, not the
        # actual environment schedule. Compare to exact single-sequence sums.
        plan = rng.random((64, 65, 65)) < 0.75
        result = audit.replay(audit.solve(), plan, high)
        self.assertEqual(result["risk"].shape, (2, 65, 4, 64))
        np.testing.assert_allclose(result["risk"][:, :, 3], 0.08, rtol=0, atol=1e-14)
        selected = high[:, 3]
        old = audit.old.replay(plan, plan, np.where(selected, 30, 1))
        for field in ("calls", "miss", "risk"):
            np.testing.assert_allclose(
                result[field][:, 3, 1:3], old[field][:, [0, 4]], rtol=0, atol=1e-13
            )
