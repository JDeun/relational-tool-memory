"""Synthetic irregular phase summaries, weighted by retained case."""

import unittest

import numpy as np
from rtm_repair_memolinkirregular_slices import late


def fixture():
    risk = np.zeros((8192, 5), np.float64)
    direction = np.arange(32) % 2
    bounds = np.tile([64, 128, 192], (32, 1))
    return risk, direction, bounds


class LateSlices(unittest.TestCase):
    def test_odd_boundaries_and_missing_direction(self):
        risk, direction, bounds = fixture()
        direction[:] = 1
        bounds[:] = [1, 4, 9]
        x = risk.reshape(32, 256, 5)
        x[:, [0, 2, 3, 6, 7, 8, 132, 255], 0] = 1
        x[:, [1, 4, 5, 9, 131], 1] = 1
        z = late(risk, direction, bounds)
        np.testing.assert_array_equal(z["lateN"][1], 32 * np.array([1, 2, 3, 124]))
        np.testing.assert_allclose(z["lateMean"][1, :, 0], [1, 1, 1, 2 / 124])
        np.testing.assert_array_equal(z["lateMean"][1, :, 1], 0)
        np.testing.assert_array_equal(z["lateN"][0], 0)
        np.testing.assert_array_equal(z["lateMean"][0], 0)

    def test_case_not_stream_weighting(self):
        risk, direction, bounds = fixture()
        direction[:] = 1
        direction[:2] = 0
        bounds[:2] = [[4, 64, 192], [9, 128, 192]]
        risk[:256] = 1
        risk[512:, :] = np.arange(5) / 4
        z = late(risk.astype(np.float32), direction, bounds)
        np.testing.assert_array_equal(z["lateN"][0], [7, 90, 96, 64])
        np.testing.assert_allclose(
            z["lateMean"][0, :, 0], [2 / 7, 30 / 90, 64 / 96, 1 / 2]
        )
        np.testing.assert_array_equal(z["lateN"][1], 30 * 32)
        np.testing.assert_array_equal(
            z["lateMean"][1], np.tile(np.arange(5) / 4, (4, 1))
        )

    def test_invalid_input(self):
        risk, direction, bounds = fixture()
        for r, d, b, name in (
            (risk[:-1], direction, bounds, "risk"),
            (risk.astype(int), direction, bounds, "risk"),
            (risk, direction[:, None], bounds, "direction"),
            (risk, direction + 1, bounds, "direction"),
            (risk, direction, bounds[:, :2], "bounds"),
            (risk, direction, bounds.astype(float), "bounds"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                late(r, d, b)
        for cuts in ([0, 64, 128], [32, 32, 200], [150, 100, 210], [32, 64, 256]):
            bounds[0] = cuts
            with self.assertRaisesRegex(ValueError, "bounds"):
                late(risk, direction, bounds)
