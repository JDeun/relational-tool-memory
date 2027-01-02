"""Analytic toy cases for the independent probe audit."""

import unittest

import numpy as np
from rtm_revive_audit import audit, delays


class AuditTests(unittest.TestCase):
    def test_uniform_noise(self):
        value, best, decode = audit(np.zeros((4, 4), int), np.eye(8)[7])
        np.testing.assert_array_equal(value, [1 / 16, 1 / 16, 1 / 256, 1 / 256])
        self.assertEqual(best, 0)
        self.assertIsInstance(best, int)
        self.assertEqual(decode.shape, (4, 16))
        np.testing.assert_array_equal(decode[0], 16 * np.arange(16))
        np.testing.assert_array_equal(decode[1], np.arange(16))
        self.assertTrue((decode[2:] == 0).all())

    def test_snapshot_order(self):
        h = np.arange(16).reshape(4, 4)
        for index, world in enumerate(h[::-1]):
            values, best, decode = audit(h, np.eye(8)[index])
            np.testing.assert_array_equal(values, np.ones(4))
            self.assertEqual(best, 0)
            for endpoint, observation in enumerate(world):
                self.assertEqual(
                    decode[endpoint, observation], 16 * world[0] + world[1]
                )

    def test_mask_is_shared_across_services(self):
        for index in range(3):
            h = np.zeros((4, 4), int)
            h[2 - index] = [3, 12, 15, 7]
            values, best, decode = audit(h, np.eye(8)[4 + index])
            np.testing.assert_array_equal(values, [1 / 4, 1 / 4, 1, 1 / 2])
            self.assertEqual(best, 2)
            self.assertEqual(decode[0, 1], 16)
            self.assertEqual(decode[1, 12], 12)
            self.assertEqual(decode[2, 14], 44)
            self.assertEqual(decode[3, 6], 36)

    def test_round_joint_mass_before_choosing_lowest_pair(self):
        h = np.zeros((4, 4), int)
        h[-1, 0] = 1
        p = np.zeros(8)
        p[0], p[1], p[7] = 0.375 + 1e-13, 0.375 - 1e-13, 0.25
        values, best, decode = audit(h, p)
        self.assertEqual(best, 0)
        self.assertEqual(decode[2, 0], 0)
        self.assertGreater(values[2], 0.375 + 0.25 / 256)
        self.assertAlmostEqual(values[2], p[0] + 0.25 / 256, places=15)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            audit(np.full((4, 4), 16), np.eye(8)[0])
        with self.assertRaises(ValueError):
            audit(np.zeros((4, 4), int), np.zeros(8))

    def test_censored_windows(self):
        actual = delays([[0, 0, 0, 1, 1, 0], [1, 0, 0, 0, 0, 1]])
        np.testing.assert_array_equal(
            actual, [[3, 2, 1, 0, -1, -1], [0, 3, 3, 2, -1, -1]]
        )
        for size in range(3):
            self.assertTrue((delays(np.ones((2, size), int)) == -1).all())
