"""Synthetic resource measurements with paired batches and repeated timings."""

import unittest

import numpy as np
from rtm_repair_memodayprofile_stats import summarize


def _raw():
    out = {}
    for i, name in enumerate(("full1", "full8", "cached1", "cached8")):
        n = (128, 32, 128, 32)[i]
        x = np.zeros((n, 4, 4), dtype=np.float64)
        x[..., 0] = (i + 1) * np.array([2, 4, 1, 8])
        x[..., 1] = [0, 2, 4, 8]
        x[..., 2] = np.array([0, 1, 2, 3]) * 2**20
        x[..., 3] = x[..., 2] + 10 * 2**20
        out[name] = x
    return out


class CostStatsTest(unittest.TestCase):
    def test_batch_units_order_and_peak_allocations(self):
        raw = _raw()
        raw["full8"][0, 1, 2] = 7 * 2**20
        raw["full8"][-1, 1, 3] = 22 * 2**20
        stats = summarize(dict(reversed(list(raw.items()))))
        for i, batch in enumerate((1, 8, 1, 8)):
            wall = (i + 1) * np.array([2, 4, 1, 8])
            np.testing.assert_array_equal(stats["p50"][i], wall)
            np.testing.assert_array_equal(stats["p95"][i], wall)
            np.testing.assert_allclose(stats["rps"][i], batch * 1000 / wall)
            np.testing.assert_allclose(
                stats["cpuMs"][i], np.array([0, 2, 4, 8]) / batch
            )
            change = np.array([100, -50, 300, -87.5])
            np.testing.assert_allclose(stats["change"][i], change)
            np.testing.assert_allclose(
                stats["interval"][i], np.repeat(change[:, None], 2, axis=1)
            )
        np.testing.assert_array_equal(stats["incrementMiB"][1], [0, 7, 2, 3])
        np.testing.assert_array_equal(stats["peakMiB"][1], [10, 22, 12, 13])

    def test_ratios_of_sums_paired_resampling_and_ties(self):
        raw = _raw()
        for x in raw.values():
            t = np.arange(1, len(x) + 1)
            x[:, 0, 0] = t
            x[:, 1, 0] = t[::-1]
            x[:, 2, 0] = x[:, 3, 0] = t
        result = summarize(raw)
        np.testing.assert_array_equal(result["change"], np.zeros((4, 4)))
        np.testing.assert_array_equal(result["interval"][:, 1:], np.zeros((4, 3, 2)))
        rng = np.random.default_rng(855104)
        for k, n in enumerate((128, 32, 128, 32)):
            # Each reversed time equals n+1 minus the corresponding reference.
            ref = rng.integers(n, size=(4096, n)).sum(axis=1) + n
            rev = n * (n + 1) - ref
            change = 100 * (rev - ref) / ref
            expected = np.percentile(change, (2.5, 97.5))
            np.testing.assert_allclose(result["interval"][k, 0], expected, atol=1e-12)
            self.assertAlmostEqual(result["p50"][k, 1], (n + 1) / 2)
            self.assertAlmostEqual(result["p95"][k, 1], 1 + 0.95 * (n - 1))
            self.assertAlmostEqual(
                result["rps"][k, 0], 2000 * (1 if n == 128 else 8) / (n + 1)
            )

    def test_invalid_measurements_and_layout(self):
        for index, value in (
            (0, 0),
            (0, np.nan),
            (1, -1),
            (2, -1),
            (2, 2**25),
            (3, np.inf),
        ):
            with self.subTest(index=index, value=value):
                raw = _raw()
                raw["full1"][0, 0, index] = value
                with self.assertRaises(ValueError):
                    summarize(raw)
        for invalid in (None, np.zeros((128, 4, 4), np.float32), np.zeros((32, 4, 4))):
            raw = _raw()
            raw["full1"] = invalid
            with self.assertRaises(ValueError):
                summarize(raw)
        with self.assertRaises(ValueError):
            summarize({})


if __name__ == "__main__":
    unittest.main()
