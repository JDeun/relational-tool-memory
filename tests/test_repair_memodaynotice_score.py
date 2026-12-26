"""Synthetic reports with balanced polarity and separately timed first questions."""

import unittest

import numpy as np
import rtm_repair_memodaynotice_score as score


def fixture():
    reports = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (64, 1, 1))
    p = np.arange(64)
    choice = p % 2
    target = reports[p, :, choice]
    truth = {"source": choice.copy(), "truth": reports, "target": target}
    pred = np.broadcast_to(
        reports.transpose(0, 2, 1)[None, :, None], (2, 64, 8, 2, 4)
    ).copy()
    pred[:, :, 1] = 0
    pred[:, :, 0, :, 1] ^= 1
    pred[:, :, 3, :, 2] ^= 1
    pred[:, :, 4:6, :, 3] = 0
    rebuild = np.stack((reports[p, :, 1 - choice], target), axis=1)
    math = np.zeros((2, 64, 7), dtype=np.int64)
    for arm in (0, 1 + choice, 3 + choice):
        math[:, p, arm] = 1
    lock = {"pred": pred, "arithmetic": math, "rebuild": np.stack([rebuild] * 2)}

    def panel():
        wall = np.full((6, 64), 100.0)
        wall[2] = 90
        sizes = np.full((6, 64), 500, dtype=np.int64)
        return {
            "timedPred": np.zeros((6, 64), dtype=np.int64),
            "wallMs": wall,
            "cpuMs": wall / 2,
            "peakExtra": sizes.copy(),
            "cacheBytes": sizes.copy(),
            "storageBytes": sizes * 2,
            "baseBytes": sizes * 4,
            "tokens": sizes,
            "forwards": np.full((6, 64), 2, dtype=np.int64),
            "mJ": np.tile([1100, 2100], (6, 8, 1)),
            "arithmetic": np.ones(64, dtype=np.int64),
        }

    return [panel(), panel()], choice, lock, truth


class NoticeTests(unittest.TestCase):
    def test_paired_effects_and_direct_energy(self):
        out = score.summarize(*fixture())
        np.testing.assert_array_equal(
            out["hits"][0], [192, 128, 256, 192, 192, 192, 256, 256]
        )
        np.testing.assert_array_equal(out["delta"][0], [0.25, 0.5, 0.25])
        np.testing.assert_array_equal(
            out["ci"][0], [[0.25, 0.25], [0.5, 0.5], [0.25, 0.25]]
        )
        np.testing.assert_array_equal(out["boostPass"], True)
        np.testing.assert_array_equal(out["passed"], True)
        np.testing.assert_array_equal(out["costPass"], True)
        np.testing.assert_array_equal(out["instructed"][:, 2], 256)
        np.testing.assert_array_equal(out["joint"][:, 1], 64)
        np.testing.assert_array_equal(out["joint"][:, 2], 256)
        np.testing.assert_array_equal(out["arithmeticHits"], 64)
        np.testing.assert_array_equal(out["timedHits"], 64)
        np.testing.assert_array_equal(out["drift"], 0)
        np.testing.assert_array_equal(out["energyJ"][:, 0], 8)
        self.assertEqual(out["joulesPerCorrect"][1, 0], 0.125)
        self.assertEqual(out["throughput"][1, 0], 10.0)
        self.assertEqual(out["goodput"][1, 0], 10.0)
        self.assertEqual(out["storagePeak"][0, 1], 1000)

    def test_true_source_only_changes_conflicts(self):
        raw, choice, lock, truth = fixture()
        truth["source"][::2] ^= 1
        truth["target"] = truth["truth"][np.arange(64), :, truth["source"]]
        result = score.summarize(raw, choice, lock, truth)
        self.assertEqual(result["correctSources"], 32)
        self.assertEqual(result["hits"][0, 2], 192)
        self.assertEqual(result["fidelity"][0, 2], 256)
        np.testing.assert_array_equal(result["byAgreement"][0, 2], [128, 64])
        np.testing.assert_array_equal(result["byLanguage"][0, 2], [64, 128])
        np.testing.assert_array_equal(result["fidelityByLanguage"][0, 2], [128, 128])
        np.testing.assert_array_equal(result["fidelityByAgreement"][0, 2], [128, 128])

    def test_drift_outside_main_and_missing_energy(self):
        args = fixture()
        args[0][0]["timedPred"][5, 1] = 1
        args[0][1]["mJ"][0, 3] = -1
        out = score.summarize(*args)
        self.assertEqual(out["drift"][0, 5], 1)
        self.assertEqual(out["timedHits"][0, 5], 63)
        self.assertEqual(out["energyJ"][1, 0], -1)
        self.assertEqual(out["joulesPerCorrect"][1, 0], -1)
        np.testing.assert_array_equal(out["costPass"], False)
        np.testing.assert_array_equal(out["passed"], True)

    def test_exact_boost_and_math_thresholds(self):
        raw, choice, lock, truth = fixture()
        pred = lock["pred"]
        pred[:, :, 4:6] = pred[:, :, 6:8]
        pred[:, :7, 4:6, :, 3] ^= 1
        pred[:, :3, 6:8, :, 1] ^= 1
        pred[1, 3, 6, :, 1] ^= 1
        pred[1, 6, 5, :, 3] ^= 1
        lock["arithmetic"][:, 0, 1] = 0
        lock["arithmetic"][1, 1, 2] = 0
        result = score.summarize(raw, choice, lock, truth)
        np.testing.assert_array_equal(
            result["boostPass"], [[True, True], [False, False]]
        )
        np.testing.assert_array_equal(result["passed"], [True, False])
        np.testing.assert_array_equal(result["costPass"], [True, False])

    def test_rebuild_and_confidence_bound(self):
        raw, choice, lock, truth = fixture()
        lock["rebuild"][0, 0, 0, 0] ^= 1
        lock["rebuild"][1, 0, 1, 0] ^= 1
        result = score.summarize(raw, choice, lock, truth)
        np.testing.assert_array_equal(result["damagedMatch"], [255, 256])
        np.testing.assert_array_equal(result["restoredMatch"], [256, 255])
        np.testing.assert_array_equal(result["passed"], False)
        raw, choice, lock, truth = fixture()
        pred = lock["pred"]
        pred[:, :, 0] = pred[:, :, 2]
        pred[:, :2, 0, :, 1:] ^= 1
        # Six gains from one question pair can vanish under paired resampling.
        result = score.summarize(raw, choice, lock, truth)
        self.assertEqual(result["delta"][0, 0], 6 / 256)
        self.assertEqual(result["ci"][0, 0, 0], 0)
        np.testing.assert_array_equal(result["passed"], False)

    def test_malformed_pairs_and_measurements(self):
        args = fixture()
        args[3]["truth"][0, 1] = args[3]["truth"][0, 0]
        with self.assertRaises((ValueError, AssertionError)):
            score.summarize(*args)
        args = fixture()
        args[0][1]["wallMs"][1, 2] = 0
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
