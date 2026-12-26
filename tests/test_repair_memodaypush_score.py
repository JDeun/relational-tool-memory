"""Synthetic source accuracy, recovery, throughput and memory gates."""

import unittest

import numpy as np
import rtm_repair_memodaypush_score as score


def fixture():
    p = np.arange(64)
    choice = p % 2
    future = np.tile([6, 2], (64, 4, 1))
    target = future[p, :, choice]
    # Off and copy prefer room 2 regardless of the selected tool.
    pred = np.full((2, 64, 9, 4), 2, dtype=np.int64)
    pred[:, :, [3, 5]] = 6
    pred[:, :, 7] = future[p, :, 1 - choice]
    pred[:, :, 8] = target
    contrast = pred[:, :, 5:7].copy()
    math = np.zeros((2, 64, 9), dtype=np.int64)
    for arm in (0, 1 + choice, 3 + choice, 5 + choice):
        math[:, p, arm] = 1
    lock = {"pred": pred, "contrast": contrast, "arithmetic": math, "source": choice}

    def panel():
        duration = np.repeat([[0.01], [40.0], [50.0], [60.0]], 64, 1)
        peak = np.repeat([[0], [200], [300], [500]], 64, 1)
        tokens = np.repeat([[0], [50], [50], [100]], 64, 1)
        counters = np.tile([300, 1300], (4, 8, 1))
        counters[0] = -1
        return {
            "arithmetic": np.ones(64, dtype=np.int64),
            "timedPred": np.stack([target, pred[0, :, 1], target, target]),
            "wallMs": duration,
            "cpuMs": duration / 2,
            "peakExtra": peak,
            "cacheBytes": tokens * 2,
            "tokens": tokens,
            "forwards": np.repeat([[0], [2], [2], [2]], 64, 1),
            "mJ": counters,
        }

    return future, [panel(), panel()], lock, {"source": choice.copy(), "target": target}


class PushTest(unittest.TestCase):
    def test_order_and_units(self):
        result = score.summarize(*fixture())
        np.testing.assert_array_equal(result["joint"], [[0, 0, 256, 256, 256]] * 2)
        np.testing.assert_array_equal(
            result["hits"], [[128, 128, 256, 256, 256, 256]] * 2
        )
        np.testing.assert_array_equal(result["instructed"][0, 1], [0, 256])
        np.testing.assert_array_equal(result["hitsByGroup"][:, 1], 32)
        np.testing.assert_array_equal(result["byGroup"][:, 3], 64)
        np.testing.assert_array_equal(result["arithmeticHits"], 64)
        np.testing.assert_array_equal(result["drift"], 0)
        np.testing.assert_array_equal(result["passed"], True)
        np.testing.assert_array_equal(result["costPass"], True)
        np.testing.assert_array_equal(result["directWin"], False)
        np.testing.assert_allclose(
            result["goodput"][0], [400000, 50, 80, 256000 / 3840]
        )
        np.testing.assert_array_equal(result["cpuMs"][:, 2], 1600.0)
        np.testing.assert_array_equal(result["energyJ"][0], [-1, 8, 8, 8])
        np.testing.assert_array_equal(
            result["joulesPerCorrect"][0], [-1, 8 / 128, 8 / 256, 8 / 256]
        )

    def test_chosen_source_is_not_truth(self):
        future, raw, lock, truth = fixture()
        truth["source"][16:32] ^= 1
        truth["target"] = future[np.arange(64), :, truth["source"]]
        out = score.summarize(future, raw, lock, truth)
        self.assertEqual(out["correctSources"], 48)
        np.testing.assert_array_equal(out["hitsByGroup"][0, 3], [64, 0, 64, 64])
        np.testing.assert_array_equal(out["hits"][:, 5], 192)
        np.testing.assert_array_equal(out["joint"][:, 3], 256)
        np.testing.assert_array_equal(out["arithmeticHits"], 64)

    def test_drift_changes_throughput_and_energy(self):
        args = fixture()
        raw = args[1][1]
        raw["timedPred"][2, 0, 0] = 2
        raw["mJ"][3, 0] = 0
        raw["mJ"][1, 3] = -1
        raw["wallMs"][2] = np.arange(1, 65)
        out = score.summarize(*args)
        self.assertEqual(out["hits"][1, 3], 256)
        self.assertEqual(out["timedHits"][1, 2], 255)
        self.assertEqual(out["drift"][1, 2], 1)
        np.testing.assert_allclose(out["wallQuantile"][1, 2], [32.5, 60.85])
        self.assertAlmostEqual(out["goodput"][1, 2], 255000 / 2080)
        np.testing.assert_array_equal(out["joulesPerCorrect"][1], [-1, -1, 8 / 255, -1])

    def test_integer_thresholds_and_rebuild(self):
        args = fixture()
        lock = args[2]
        lock["arithmetic"][0, 0, 5] = 0
        lock["arithmetic"][1, 1, 6] = 0
        lock["arithmetic"][1, 2, 5] = 0
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["improved"], True)
        np.testing.assert_array_equal(out["passed"], [True, False])
        lock["pred"][0, 1, 8, 0] = 6
        lock["pred"][1, 0, 7, 0] = 6
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["improved"], False)
        np.testing.assert_array_equal(out["restoredMatch"], [255, 256])
        np.testing.assert_array_equal(out["damagedMatch"], [256, 255])
        args = fixture()
        for i, n in enumerate((12, 13)):
            # All but n copies now follow both sources.
            arm = args[2]["pred"][i, :, 1]
            arm.flat[n:] = 6
        np.testing.assert_array_equal(score.summarize(*args)["improved"], [False, True])

    def test_cost_requires_matched_policies_and_smaller_peak(self):
        args = fixture()
        args[1][0]["tokens"][2, :2] = [49, 51]
        args[1][1]["peakExtra"][2, 0] = 500
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["costPass"], False)
        np.testing.assert_array_equal(out["tokens"][:, 2] * 2, out["tokens"][:, 3])

    def test_invalid_input(self):
        args = fixture()
        args[1][0]["wallMs"][2, 0] = 0
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[1][1]["timedPred"][2, 0, 0] = 0
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
