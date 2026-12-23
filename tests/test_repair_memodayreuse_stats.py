"""Synthetic timing checks for sequential lookups with one-time setup."""

import unittest

import numpy as np
from rtm_repair_memodayreuse_stats import cost


def _fixture():
    family = np.random.default_rng(19).permutation(np.tile(np.arange(32), 8))
    times = np.zeros((256, 4, 17, 2))
    times[:, :, 0, :] = [24, 6]
    times[:, :, 1, 0] = [0, 10, 4, 8]
    times[:, :, 1, 1] = [0, 3, 2, 5]
    times[:, :, 2:7, 0] = np.array([4, 1, 3, 2])[:, None]
    times[:, :, 7:12, 0] = 10
    times[:, :, 12:, 0] = 20
    times[:, :, 2:, 1] = np.arange(1, 16)
    peaks = np.zeros((256, 4, 2))
    peaks[..., 1] = 8 * 2**20
    peaks[1, :, 0] = np.arange(4) * 2**20
    peaks[-1, 1, 1] = 9.5 * 2**20
    return {"cost": times, "peaks": peaks}, family


class TestReuseCosts(unittest.TestCase):
    def test_setup_once_horizon_boundaries_and_units(self):
        raw, family = _fixture()
        result = cost(raw, family)
        for key in ("mean", "p50", "p95", "rps", "cpuMs", "change"):
            self.assertEqual(result[key].shape, (2, 4, 4))
        self.assertEqual(result["interval"].shape, (2, 4, 4, 2))
        np.testing.assert_array_equal(result["stageMean"], raw["cost"][0])
        np.testing.assert_allclose(result["incrementMiB"], [0, 1, 2, 3])
        np.testing.assert_allclose(result["peakMiB"], [8, 9.5, 8, 8])
        for encoding in (0, 1):
            for k, n in enumerate((1, 5, 10, 15)):
                wall = np.array([0, 10, 4, 8]) + min(n, 5) * np.array([4, 1, 3, 2])
                wall += (50 if n >= 10 else 0) + (100 if n == 15 else 0)
                cpu = np.array([0, 3, 2, 5]) + n * (n + 1) // 2
                if encoding == 0:
                    wall += 24
                    cpu += 6
                for key in ("mean", "p50", "p95"):
                    np.testing.assert_allclose(result[key][encoding, k], wall)
                np.testing.assert_allclose(result["rps"][encoding, k], 1000 * n / wall)
                np.testing.assert_allclose(result["cpuMs"][encoding, k], cpu / n)
                a, b = wall[[1, 3, 3, 2]], wall[[0, 2, 1, 0]]
                delta = 100 * (a - b) / b
                np.testing.assert_allclose(result["change"][encoding, k], delta)
                np.testing.assert_allclose(
                    result["interval"][encoding, k],
                    np.repeat(delta[:, None], 2, axis=1),
                )

    def test_paired_family_bootstrap_and_ratio_of_sums(self):
        raw, family = _fixture()
        times = raw["cost"]
        times[:, :, 1] = 0
        times[..., 0][:, (0, 2), 2:] = family[:, None, None] + 1
        times[..., 0][:, (1, 3), 2:] = 32 - family[:, None, None]
        out = cost(raw, family)
        np.testing.assert_array_equal(out["change"], np.zeros((2, 4, 4)))
        np.testing.assert_array_equal(out["interval"][:, :, 2:], np.zeros((2, 4, 2, 2)))
        draws = np.random.default_rng(855803).integers(32, size=(4096, 32))
        for i, overhead in enumerate((24, 0)):
            for k, n in enumerate((1, 5, 10, 15)):
                ref = (overhead + (draws + 1) * n).sum(1)
                new = (overhead + (32 - draws) * n).sum(1)
                expected = np.percentile(100 * (new - ref) / ref, [2.5, 97.5])
                for j in range(2):
                    np.testing.assert_allclose(out["interval"][i, k, j], expected)
                self.assertAlmostEqual(out["p50"][i, k, 0], overhead + 16.5 * n)
                self.assertAlmostEqual(out["p95"][i, k, 0], overhead + 31 * n)

    def test_bad_groups_measurements_and_shapes(self):
        raw, family = _fixture()
        for bad in (family[:-1], family.astype(np.float64), family % 31, family + 1):
            with self.assertRaises(ValueError):
                cost(raw, bad)
        for key in ("cost", "peaks"):
            for bad in (None, raw[key][:-1], raw[key].astype(np.float32)):
                with self.assertRaises(ValueError):
                    cost({**raw, key: bad}, family)
        for key, idx, value in (
            ("cost", (1, 2, 0, 0), np.inf),
            ("cost", (1, 2, 1, 1), -1),
            ("cost", (1, 2, 16, 0), 0),
            ("peaks", (0, 1, 1), np.nan),
            ("peaks", (0, 1, 0), -1),
            ("peaks", (0, 1, 0), 10 * 2**20),
        ):
            corrupted = raw[key].copy()
            corrupted[idx] = value
            with self.assertRaises(ValueError):
                cost({**raw, key: corrupted}, family)


if __name__ == "__main__":
    unittest.main()
