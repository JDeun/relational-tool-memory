"""Synthetic gain ordering, paired orientations and transferred marker shifts."""

import unittest

import numpy as np
from rtm_repair_queryshift_controls import external


class QueryShiftControls(unittest.TestCase):
    def setUp(self):
        # The two signed support chords both point along y. The output
        # direction z is independent of the xy plane of each input.
        markers = np.array(
            [[0, 2, 0], [0, -1, 0], [0, 3, 0], [0, -5, 0], [7, 0, 0]], dtype=np.float32
        )
        self.middle = np.tile(markers, (128, 2, 1, 1))
        self.tail = self.middle.copy()
        self.tail[:, :, 4] = [4, 3, 0]
        self.variant = np.tile([0, 0, 1, 1], (128, 1))
        signed = np.array(
            [[1, -1, 1, -1], [-1, 1, -1, 1], [-1, 1, 1, -1], [1, -1, -1, 1]]
        )
        self.labels = np.tile(signed[:, None, None, :], (1, 128, 2, 1))
        self.labels[:, :, 1] *= -1
        self.d = np.tile(np.array([0.4, -0.4, 0.3, -0.3])[:, None], (1, 128))
        self.axis = np.array([0, 0, 1])
        self.neutral = np.zeros((128, 2, 2))
        self.off = np.linspace(-43, 43, 128)
        self.neutral[:] = [[4, 3], [2, 1]]
        self.neutral[:, 1, 1] += self.off

    def report(self):
        return external(
            self.middle,
            self.tail,
            self.labels,
            self.variant,
            self.d,
            self.axis,
            self.neutral,
        )

    def test_analytic_three_modes_and_all_gains(self):
        values = self.report()
        self.assertEqual(values.shape, (4, 243, 128))
        self.assertEqual(values.dtype, np.int8)
        # Directly moving (4,3) yields a capped step (+.3,-.4).
        # Moving (7,0) first and transporting to length 5 adds +.5 to y.
        coordinates = np.array([[4, 3], [4.3, 2.6], [4, 3.5]], np.float32).astype(float)
        amplitude = 0.6 * coordinates[:, 1] / np.linalg.norm(coordinates, axis=1)
        gains = np.r_[0, 2.0 ** np.arange(-1, 7)]
        for w in range(4):
            episode = amplitude * (1, -1, 0, 0)[w]
            scores = (
                self.off[None, None, None, :]
                + gains[None, :, None, None] * self.d[w]
                + gains[None, None, :, None] * episode[:, None, None, None]
            )
            expected = np.where(abs(scores) <= 1e-12, 0, np.sign(scores))
            np.testing.assert_array_equal(values[w].reshape(3, 9, 9, 128), expected)

    def test_rounding_at_ties(self):
        # With gain g=0,h=1, cancelling the FP32 late projection gives
        # an exact tie. Using the unrounded transported query changes it.
        self.neutral.fill(0)
        for i, coords in enumerate(([4, 3], [4.3, 2.6], [4, 3.5])):
            q = np.array(coords, dtype=np.float32).astype(float)
            self.neutral[i, 0, 0] = -0.6 * q[1] / np.linalg.norm(q)
        self.neutral[3:7, 0, 0] = [1e-12, -1e-12, 1.1e-12, -1.1e-12]
        result = self.report()
        for i in range(3):
            self.assertEqual(result[0, 81 * i + 2, i], 0)
            np.testing.assert_array_equal(result[0, 81 * i, 3:7], [0, 0, 1, -1])

    def test_unpaired_agreement_and_permuted_support(self):
        self.tail[:, 1, 4] = [4, -3, 0]
        self.neutral.fill(0)
        values = self.report()
        # Opposite display orientations have equal signed reads here.
        np.testing.assert_array_equal(values[0, :9], 0)
        rng = np.random.default_rng(7257)
        for row in range(128):
            order = rng.permutation(4)
            for arr in self.middle, self.tail:
                arr[row, :, :4] = arr[row][:, order]
            self.variant[row] = self.variant[row, order]
            self.labels[:, row] = self.labels[:, row][:, :, order]
        np.testing.assert_array_equal(self.report(), values)

    def test_random_geometry_and_identity_transport(self):
        rng = np.random.default_rng(24)
        self.middle = rng.normal(size=(128, 2, 5, 8)).astype(np.float32)
        self.tail = self.middle.copy()
        self.axis = np.eye(8)[4]
        self.neutral *= 0.05
        result = self.report()
        np.testing.assert_array_equal(result[:, 81:162], result[:, 162:])
        self.assertTrue(np.any(result[:, :81] != result[:, 81:162]))

    def test_invalid_inputs(self):
        for arr, value in (
            (self.labels, -1),
            (self.variant, 1),
            (self.d, 1.1),
            (self.neutral, np.inf),
        ):
            old = arr.flat[0]
            arr.flat[0] = value
            with self.assertRaises(ValueError):
                self.report()
            arr.flat[0] = old
        self.tail[2, 1, 4] = 0
        with self.assertRaises(ValueError):
            self.report()
