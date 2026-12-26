"""Synthetic event-level checks of capped orientation updates."""

import unittest

import numpy as np
from rtm_repair_cap_check import transition


def example():
    forecast = np.array([0.0, 0.27, 0.8, 1.0])
    weight = np.array(
        [[[1, 0], [2, 1]], [[4, 6], [3, 1]], [[3, 0], [6, 0]], [[3, 1], [9, 4]]],
        dtype=float,
    )
    return forecast, weight / weight.sum()


class RepairCapCheckTest(unittest.TestCase):
    def test_individual_events_and_mean_preservation(self):
        p, weight = example()
        h, b = 0.023, 0.081
        got = transition(p, weight, h, b)
        self.assertEqual(got.shape, (2, 2, 129, 129))
        self.assertTrue((got >= 0).all())
        np.testing.assert_allclose(got.sum(axis=-1), 1, atol=1e-14, rtol=0)
        grid = np.arange(129) / 128
        for direction, buy in np.ndindex(2, 2):
            for k in (0, 1, 19, 64, 110, 126, 128):
                row = np.zeros(129)
                mean = 0.0
                for i, fault, flip in np.ndindex(weight.shape):
                    report = fault ^ flip ^ direction
                    chance = p[i] if report == 1 else 1 - p[i]
                    likelihood = 0.9 * chance + 0.1 * (1 - chance)
                    w = grid[k]
                    if buy:
                        w = (w * likelihood) / (
                            w * likelihood + (1 - w) * (1 - likelihood)
                        )
                    predicted = (1 - h) * w + h * (1 - w)
                    clamped = min(max(predicted, b), 1 - b)
                    m = weight[i, fault, flip]
                    mean += clamped * m
                    row += m * np.maximum(0, 1 - np.abs(grid - clamped) * 128)
                np.testing.assert_allclose(
                    got[direction, buy, k], row, atol=5e-14, rtol=0
                )
                self.assertAlmostEqual(got[direction, buy, k] @ grid, mean, places=13)

    def test_no_inspection_and_uninformative_forecast(self):
        _, weight = example()
        kernel = transition(np.full(4, 0.5), weight, 0, 0)
        np.testing.assert_allclose(
            kernel, np.broadcast_to(np.eye(129), kernel.shape), atol=1e-14, rtol=0
        )

    def test_extremes_and_orientation_mirror(self):
        p, weight = example()
        for h, b in ((0.5, 0), (0.05, 0.5)):
            out = transition(p, weight, h, b)
            np.testing.assert_allclose(out[..., 64], 1)
            np.testing.assert_array_equal(np.delete(out, 64, axis=-1), 0)
        out = transition(p, weight, 0.04, 0.07)
        np.testing.assert_allclose(out[0], out[1, :, ::-1, ::-1], atol=5e-14, rtol=0)
        np.testing.assert_array_equal(out[0, 0], out[1, 0])

    def test_invalid_inputs(self):
        p, weight = example()
        for args in (
            (p[:, None], weight, 0, 0),
            (p, weight[:, 0], 0, 0),
            (p + 1, weight, 0, 0),
            (p, 2 * weight, 0, 0),
            (p, weight * np.nan, 0, 0),
            (p, weight, -0.01, 0),
            (p, weight, 0, 0.51),
            (p, weight, np.nan, 0),
        ):
            with self.assertRaises(ValueError):
                transition(*args)
