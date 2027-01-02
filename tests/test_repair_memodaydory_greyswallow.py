import unittest

import numpy as np
import rtm_repair_memodaydory_greyswallow as r


class Anytime(unittest.TestCase):
    def test_ratio(self):
        for i in range(8):
            np.testing.assert_allclose(
                (r.VALUES[:, i, None] * (r.VALUES / r.VALUES[:, i, None])).sum(0), 1
            )

    def test_repeated(self):
        x = np.full((1, 12), 6)
        value, n = r.stop(x, r.VALUES)
        self.assertEqual(value[0], 6)
        self.assertEqual(n[0], 4)

    def test_noise(self):
        self.assertAlmostEqual(r.VALUES[[1, 3, 5, 7], 0].sum(), r.E)

    def test_sensor(self):
        v = np.array([[int(b) for b in f"{i:04b}"] for i in range(16)])
        expected = (v[:, :3] ^ v[:, 3:]) @ np.array([1, 2, 4])
        np.testing.assert_array_equal(r.combine(v), expected)
        self.assertTrue(np.all((r.combine(v) >= 0) & (r.combine(v) < 8)))

    def test_path(self):
        v = np.array([[int(b) for b in f"{i:04b}"] for i in range(16)])

        class Device:
            def random(self, shape):
                return (1 - v).reshape(shape)

        expected = (v[:, :3] ^ v[:, 3:]) @ np.array([1, 2, 4])
        np.testing.assert_array_equal(
            r.measure(Device(), np.zeros(1, dtype=int), 16)[0], expected
        )
        for row in r.trial(703999885).values():
            self.assertEqual(sum(row[:3]), 512)
