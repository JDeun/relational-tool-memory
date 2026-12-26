"""Synthetic checks of the squared-distance reconstruction for R6124."""

import unittest

import numpy as np
from rtm_repair_group_geometry import reconstruct


def projection(x):
    # Independent directed line through the midpoint of two past records.
    a, b, *queries = x
    direction = a - b
    squared = direction @ direction
    if squared <= 1e-12:
        return np.zeros(4)
    t = 2 * ((np.array(queries) - (a + b) / 2) @ direction) / squared
    return np.clip(t, -1, 1)


class RepairGroupGeometryTest(unittest.TestCase):
    def test_reference_with_uneven_groups_and_nontrivial_views(self):
        points = (
            np.random.default_rng(6124).normal(size=(5, 6, 2, 27)).astype(np.float32)
        )
        before = points.copy()
        full, groups = reconstruct(points)
        self.assertEqual(full.shape, (5, 4))
        self.assertEqual(groups.shape, (5, 4, 8))
        self.assertEqual(full.dtype, np.float64)
        self.assertEqual(groups.dtype, np.float64)
        for row, data in enumerate(points):
            x = data.astype(np.float64).mean(axis=1)
            np.testing.assert_allclose(full[row], projection(x), atol=1e-13, rtol=0)
            for j in range(8):
                expected = projection(x[:, np.arange(27) % 8 == j])
                np.testing.assert_allclose(
                    groups[row, :, j], expected, atol=1e-13, rtol=0
                )
        np.testing.assert_array_equal(points, before)

    def test_endpoint_sign_midpoint_and_clipping(self):
        x = np.array([2.0, 0, 2, 0, 1, -4])[None, :, None, None]
        points = np.broadcast_to(x, (1, 6, 2, 3))
        full, groups = reconstruct(points)
        np.testing.assert_array_equal(full, [[1, -1, 0, -1]])
        np.testing.assert_array_equal(
            groups[..., :3], np.repeat(full[..., None], 3, axis=-1)
        )
        np.testing.assert_array_equal(groups[..., 3:], 0)

    def test_exact_threshold_distinct_group_and_global_degeneracy(self):
        points = np.zeros((3, 6, 2, 8))
        # Duplicate past records need no signal even with very different queries.
        points[0, 2:] = 4
        points[1, 0, :, 0] = 1e-6
        points[2, 0, :, :3] = [1e-6, 0.8e-6, 1.1e-6]
        full, groups = reconstruct(points)
        np.testing.assert_array_equal(full[:2], 0)
        np.testing.assert_array_equal(groups[:2], 0)
        np.testing.assert_array_equal(full[2], -1)
        expected = np.zeros((4, 8))
        expected[:, 2] = -1
        np.testing.assert_array_equal(groups[2], expected)

    def test_view_invariance_and_record_reversal(self):
        points = np.random.default_rng(6125).normal(size=(2, 6, 2, 16))
        original = reconstruct(points)
        reversed_views = points.copy()
        reversed_views[:, ::2] = points[:, ::2, ::-1]
        reversed_past = points[:, [1, 0, 2, 3, 4, 5]]
        for a, b, c in zip(
            original,
            reconstruct(reversed_views),
            reconstruct(reversed_past),
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a, -c)

    def test_shifted_coordinates_permute_only_group_axis(self):
        points = np.random.default_rng(6126).normal(size=(3, 6, 2, 24))
        full, groups = reconstruct(points)
        shifted_full, shifted_groups = reconstruct(np.roll(points, 1, axis=-1))
        np.testing.assert_allclose(shifted_full, full, atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            shifted_groups, np.roll(groups, 1, axis=-1), atol=1e-13, rtol=0
        )
        self.assertFalse(np.allclose(groups, shifted_groups))

    def test_reject_nonfinite_or_wrong_shape(self):
        for points in (
            np.zeros((2, 5, 2, 4)),
            np.zeros((2, 6, 3, 4)),
            np.full((2, 6, 2, 4), np.nan),
        ):
            with self.assertRaises(ValueError):
                reconstruct(points)
