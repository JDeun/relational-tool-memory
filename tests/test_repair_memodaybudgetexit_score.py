"""R8946 synthetic request and GPU counter panels."""

import unittest

import numpy as np
import rtm_repair_memodaybudgetexit_score as score


def capture():
    shape = (5, 64, 4)
    wall = np.array([100, 90, 80, 60, 120], dtype=float)
    start = np.arange(40, dtype=np.int64).reshape(5, 8) * 10000 + 2**54
    end = start + np.array([1000, 900, 800, 600, 1200])[:, None]
    early = np.zeros(shape, dtype=np.int64)
    early[2:4, :, 1:] = 1
    return {
        "wallMs": np.broadcast_to(wall[:, None, None], shape).copy(),
        "peakExtra": np.full(shape, 100, dtype=np.int64),
        "tokens": np.full(shape, 12, dtype=np.int64),
        "stateBytes": np.zeros(shape, dtype=np.int64),
        "early": early,
        "mJ": np.stack((start, end), -1),
    }


class BudgetExitScoreTest(unittest.TestCase):
    def setUp(self):
        self.raw = [capture(), capture()]
        target = np.tile([0, 1, 0, 1], (64, 1))
        self.truth = {"target": target}
        self.lock = {"pred": np.broadcast_to(target, (2, 5, 64, 4)).copy()}

    def evaluate(self):
        return score.summarize(self.raw, self.lock, self.truth)

    def test_units_and_order(self):
        result = self.evaluate()
        for key, value in result.items():
            self.assertEqual(value.shape, (2, 5), key)
        self.assertTrue(result["passed"].all())
        np.testing.assert_array_equal(result["hits"], 256)
        np.testing.assert_array_equal(result["tokens"], 256 * 12)
        np.testing.assert_array_equal(result["peak"], 100)
        np.testing.assert_array_equal(result["exits"][0], [0, 0, 192, 192, 0])
        wall = np.array([100, 90, 80, 60, 120])
        np.testing.assert_array_equal(result["wallMs"][1], 256 * wall)
        np.testing.assert_array_equal(result["p95"][0], wall)
        np.testing.assert_allclose(result["goodput"][1], 1000 / wall)
        np.testing.assert_allclose(result["joulesPerCorrect"][0], wall * 0.08 / 256)
        ratios = np.array([90 / 120, 60 / 90, 60 / 100, 60 / 80, 80 / 100])
        np.testing.assert_allclose(result["goodputRatio"][0], 1 / ratios)
        np.testing.assert_allclose(result["energyRatio"][1], ratios)

    def test_unrounded_ratios_and_peak_boundary(self):
        row = self.raw[0]
        row["wallMs"][0] = 21
        row["wallMs"][3] = 20
        row["mJ"][3, :, 1] = row["mJ"][3, :, 0] + 950
        row["peakExtra"][3, 0, 0] = 101
        result = self.evaluate()
        self.assertEqual(result["goodputRatio"][0, 2], 1.05)
        self.assertEqual(result["energyRatio"][0, 2], 0.95)
        self.assertTrue(result["passed"][0, 2])
        for key, idx, amount in (
            ("wallMs", (3, 0, 0), 0.000001),
            ("mJ", (3, 0, 1), 1),
            ("peakExtra", (3, 0, 0), 1),
        ):
            with self.subTest(key=key):
                row[key][idx] += amount
                np.testing.assert_array_equal(
                    self.evaluate()["passed"][:, 2], [False, True]
                )
                row[key][idx] -= amount

    def test_tail_latency_uses_interpolation(self):
        wall = self.raw[1]["wallMs"][3].reshape(-1)
        wall[242] = 102
        wall[243:] = 106
        result = self.evaluate()
        self.assertEqual(result["p95"][1, 3], 103)
        self.assertTrue(result["passed"][1, 2])
        wall[242] += 0.000001
        self.assertFalse(self.evaluate()["passed"][1, 2])

    def test_hits_change_goodput_and_energy(self):
        self.lock["pred"][0, 3, 0, :2] ^= 1
        self.lock["pred"][1, 3, 0, :3] ^= 1
        result = self.evaluate()
        np.testing.assert_array_equal(result["deltaHits"][:, 2], [-2, -3])
        np.testing.assert_array_equal(result["passed"][:, 2], [True, False])
        self.assertAlmostEqual(result["goodput"][0, 3], 254 / 15.36)
        self.assertAlmostEqual(result["joulesPerCorrect"][0, 3], 4.8 / 254)

    def test_invalid_panels(self):
        for key, idx, bad in (
            ("mJ", (0, 0, 0), -1),
            ("mJ", (3, 7, 1), self.raw[0]["mJ"][3, 7, 0]),
            ("early", (2, 0, 0), 2),
            ("wallMs", (4, 0, 1), np.nan),
            ("wallMs", (4, 0, 1), 0),
            ("tokens", (0, 0, 0), 0),
            ("peakExtra", (1, 3, 2), -1),
            ("stateBytes", (1, 3, 2), -1),
        ):
            with self.subTest(key=key, bad=bad):
                self.raw[0] = capture()
                self.raw[0][key][idx] = bad
                with self.assertRaises(ValueError):
                    self.evaluate()

    def test_invalid_verdicts_and_no_hits(self):
        self.lock["pred"][0, 4] ^= 1
        with self.assertRaisesRegex(ValueError, "No correct"):
            self.evaluate()
        self.lock["pred"][0, 4] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            self.evaluate()
        self.lock["pred"] = self.lock["pred"][:, :4]
        with self.assertRaisesRegex(ValueError, "shape"):
            self.evaluate()
