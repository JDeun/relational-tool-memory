"""Synthetic independent query-shift geometry and finite precision checks."""

import unittest

import numpy as np
from rtm_repair_queryshift_check import rebuild


class QueryShiftCheck(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7257)
        self.hidden = self.rng.normal(size=(24, 5, 9)).astype(np.float32)
        self.signs = np.tile([1, -1, 1, -1], (24, 1))
        self.variant = np.tile([0, 0, 1, 1], (24, 1))
        self.d = np.linspace(-1, 1, 24)
        self.axis = self.rng.normal(size=9)
        self.axis /= np.linalg.norm(self.axis)

    def report(self, polarity=1):
        return rebuild(
            self.hidden, self.signs, self.variant, self.d, self.axis, polarity
        )

    def test_compare_to_joint_normal_equations(self):
        edited, part = self.report()
        self.assertEqual(edited.shape, (24, 9))
        self.assertEqual(edited.dtype, np.float32)
        self.assertEqual(part.dtype, np.float64)
        self.assertEqual(part.shape, (24, 2))
        for i, row in enumerate(self.hidden.astype(float)):
            a, b, c, e, q = row / np.linalg.norm(row, axis=1, keepdims=True)
            change = np.zeros_like(q)
            for v, (pos, neg) in enumerate(((a, b), (c, e))):
                z = (pos - neg) / 2
                center = (pos + neg) / 2
                p = np.clip(((q - center) @ z) / (z @ z), -1, 1)
                self.assertAlmostEqual(part[i, v], p, places=13)
                change += (self.d[i] - p) * z / 2
            directions = np.vstack([q, self.axis])
            coefficients = np.linalg.solve(
                directions @ directions.T, directions @ change
            )
            change -= coefficients @ directions
            if np.linalg.norm(change) > 0.1:
                change *= 0.1 / np.linalg.norm(change)
            scale = np.linalg.norm(row[4])
            expected = (row[4] + scale * change).astype(np.float32)
            np.testing.assert_array_equal(edited[i], expected)
            observed = (edited[i] - row[4]) / scale
            np.testing.assert_allclose(directions @ observed, 0, atol=6e-8)
            self.assertLessEqual(np.linalg.norm(observed), 0.10000006)

    def test_axis_rank_cutoff_clip_and_unscaled_output(self):
        # Both inputs have span along y. A nearly parallel axis leaves
        # this direction available until its rejected norm exceeds 1e-6.
        hidden = np.array(
            [[[0, 2, 0], [0, -3, 0], [0, 1, 0], [0, -4, 0], [5, 0, 0]]], np.float32
        )
        for angle, shift in ((0, 0.5), (0.99e-6, 0.5), (1.01e-6, 0), (np.pi / 2, 0)):
            axis = np.array([np.cos(angle), np.sin(angle), 0])
            for direction in (-1, 0, 1):
                actual, part = rebuild(
                    hidden,
                    self.signs[:1],
                    self.variant[:1],
                    np.ones(1),
                    axis,
                    direction,
                )
                np.testing.assert_allclose(
                    actual, [[5, direction * shift, 0]], atol=1e-13
                )
                np.testing.assert_array_equal(part, 0)
        # Below the cap the proportional step is preserved.
        actual, _ = rebuild(
            hidden, self.signs[:1], self.variant[:1], np.array([0.02]), [1, 0, 0], 1
        )
        np.testing.assert_allclose(actual, [[5, 0.1, 0]], atol=1e-8)

    def test_degenerate_and_saturated_projections(self):
        hidden = np.array(
            [[[1, 0, 0], [1, 1e-6, 0], [1, 0, 0], [1, 4e-6, 0], [0, 3, 0]]], np.float32
        )
        for flip in (-1, 1):
            actual, part = rebuild(
                hidden,
                self.signs[:1] * flip,
                self.variant[:1],
                np.array([0.5]),
                [1, 0, 0],
                0,
            )
            np.testing.assert_array_equal(part, [[0, -flip]])
            np.testing.assert_array_equal(actual, hidden[:, 4])

    def test_permutations_and_sign_invariance(self):
        edited, part = self.report()
        for i in range(24):
            perm = self.rng.permutation(4)
            self.hidden[i, :4] = self.hidden[i, perm]
            self.signs[i] = self.signs[i, perm]
            self.variant[i] = self.variant[i, perm]
        x, p = self.report()
        np.testing.assert_array_equal(x, edited)
        np.testing.assert_array_equal(p, part)
        self.signs *= -1
        self.d *= -1
        x, p = self.report()
        np.testing.assert_array_equal(x, edited)
        np.testing.assert_allclose(p, -part, atol=1e-14)
        self.variant = 1 - self.variant
        np.testing.assert_allclose(self.report()[1], p[:, ::-1], atol=1e-14)

    def test_invalid_inputs(self):
        for x, value in (
            (self.signs, -1),
            (self.variant, 1),
            (self.d, 1.1),
            (self.axis, 9),
            (self.hidden, np.nan),
        ):
            old = x.flat[0]
            x.flat[0] = value
            with self.assertRaises(ValueError):
                self.report()
            x.flat[0] = old
        for value in (True, 0.5, -2):
            with self.assertRaises(ValueError):
                self.report(value)
        self.hidden[0, 4] = 0
        with self.assertRaises(ValueError):
            self.report()
