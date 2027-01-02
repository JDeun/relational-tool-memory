"""Small hand-computed orientation projections, independent of any model."""

import unittest

import numpy as np
from rtm_repair_memodaydory_projected_check import verify


def clipped_example():
    below = np.nextafter(0.25, 0.0)
    z = np.array([0.25, -0.25, 3.0, -2.0, below, -below, 0.0])
    h = np.tile(np.array([[[3, 0], [0, 4]]], np.float32), (len(z), 1, 1))
    theta = np.array([1, -1, 0.125], np.float32)
    values = np.empty((3, len(z), 2), np.float64)
    # The half-difference has length 2.5. The common cap 0.15 leaves
    # the first endpoint with a nominal displacement (0.09,-0.12).
    for i, g in enumerate((0.25, -0.25, 1, -1, 0, 0, 0)):
        for k, sign in enumerate((0, 1, -1)):
            p, q = sign * g * 0.09, sign * g * 0.12
            values[k, i] = [
                (3 + p + q) / np.hypot(3 + p, q) + 0.125,
                (-p - 4 - q) / np.hypot(p, 4 + q) + 0.125,
            ]
    return [h, theta, z, values]


class ProjectedCheck(unittest.TestCase):
    def test_clipping_thresholds_and_sign_reversal(self):
        h, theta, z, values = clipped_example()
        self.assertLess(verify(h, theta, z, values), 1e-14)
        self.assertLess(verify(h[:, ::-1], theta, z, values[:, :, ::-1]), 1e-14)
        self.assertLess(verify(h, theta, -z, values[[0, 2, 1]]), 1e-14)
        values[2, 0, 1] += 1e-5
        with self.assertRaises(ValueError):
            verify(h, theta, z, values)

    def test_unclipped_and_strict_zero(self):
        h = np.array([[[100, 1], [100, -1]]], np.float32)
        theta = np.array([0, 1, 0], np.float32)
        z = np.array([-1.0])
        a, b = 1 / np.sqrt(10001), 2 / np.sqrt(10004)
        values = np.array([[[a, -a]], [[0, 0]], [[b, -b]]])
        self.assertLess(verify(h, theta, z, values), 1e-14)
        values[1, 0, 1] = np.nextafter(0.0, 1.0)
        with self.assertRaises(ValueError):
            verify(h, theta, z, values)
        values[1, 0, 1] = -1e-11
        self.assertEqual(verify(h, theta, z, values), 1e-11)
        values[1, 0, 1] = -3e-11
        with self.assertRaises(ValueError):
            verify(h, theta, z, values)

    def test_bias_floor_and_inclusive_output_threshold(self):
        h = np.array([[[0], [1e-15]]], np.float32)
        z = np.array([1.0])
        values = np.zeros((3, 1, 2), np.float64)
        values[:, :, 1] = float(h[0, 1, 0]) / 1e-12
        self.assertEqual(verify(h, np.array([1, 0], np.float32), z, values), 0.0)
        for bias in (-0.25, 0.25):
            theta = np.array([0, bias], np.float32)
            values.fill(bias)
            self.assertEqual(verify(h, theta, z, values), 0.0)
            values[0, 0, 0] = np.nextafter(bias, 0.0)
            with self.assertRaises(ValueError):
                verify(h, theta, z, values)

    def test_malformed_inputs(self):
        for i, value in enumerate(clipped_example()):
            for bad in (None, value.tolist(), value[:-1], value.astype(np.int32)):
                data = clipped_example()
                data[i] = bad
                with self.subTest(index=i), self.assertRaises(ValueError):
                    verify(*data)
            for bad in (np.nan, np.inf, -np.inf):
                data = clipped_example()
                data[i].flat[-1] = bad
                with self.assertRaises(ValueError):
                    verify(*data)
        h, theta, z, values = clipped_example()
        with self.assertRaises(ValueError):
            verify(h[:0], theta, z[:0], values[:, :0])
        with self.assertRaises(ValueError):
            verify(h[:, :, :0], theta[:1], z, values)
