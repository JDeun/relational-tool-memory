"""Synthetic transfer and sequential cost checks with fixed polarity thresholds."""

import unittest

import numpy as np
import rtm_repair_memodaybulletin_score as score


def fixture():
    reports = np.tile([[0, 0], [1, 1], [1, 0], [0, 1]], (64, 1, 1))
    p = np.arange(64)
    choice = p % 2
    target = reports[p, :, choice]
    truth = {"source": choice.copy(), "truth": reports, "target": target}
    zero = np.ones((2, 64, 8, 2, 4), dtype=np.int64)
    pred = zero.copy()
    pred[:, :, 0] = 0
    pred[:, :, 2] = reports.transpose(0, 2, 1)
    pred[:, :, 3] = 1 - pred[:, :, 2]
    rebuild = np.stack((reports[p, :, 1 - choice], target), axis=1)
    math = np.zeros((2, 64, 7), dtype=np.int64)
    labels = (3 * p + 1) % 8
    for arm in (0, 1 + choice, 3 + choice):
        math[:, p, arm] = labels
    lock = {
        "pred": pred,
        "zero": zero,
        "arithmetic": math,
        "rebuild": np.stack([rebuild] * 2),
    }

    def panel():
        answers = np.zeros((5, 64, 4), dtype=np.int64)
        answers[2], answers[3], answers[4] = target, 1 - target, 1
        wall = np.full((5, 64, 4), 100.0)
        wall[1] = [100, 100, 30, 30]
        wall[2] = [100, 80, 70, 70]
        size = np.full_like(answers, 100)
        forwards = np.ones_like(answers)
        forwards[1, :, 2:] = 0
        forwards[2:, :, 0] = 2
        mj = np.tile([1000, 2000], (5, 8, 1))
        mj[1, :, 1] = 1500
        return {
            "arithmetic": labels.copy(),
            "timedPred": answers,
            "wallMs": wall,
            "cpuMs": wall / 2,
            "peakExtra": size.copy(),
            "cacheBytes": size * 2,
            "storageBytes": size * 3,
            "baseBytes": size * 4,
            "reserved": size * 5,
            "tokens": forwards * 22,
            "forwards": forwards,
            "mJ": mj,
        }

    return [panel(), panel()], choice, lock, truth


class BulletinTests(unittest.TestCase):
    def test_frozen_thresholds_and_timed_paths(self):
        out = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        eq(out["hits"][0, :, 2], [128, 256])
        eq(out["yes"][0, :, 2], [256, 128])
        eq(out["changed"][0, :, 2], [0, 128])
        eq(out["constant"][0, :, 2], [64, 0])
        eq(out["joint"][0, :, 2], [64, 256])
        eq(out["instructed"][0, 1, 2], [256, 256])
        eq(out["arithmeticHits"], 64)
        eq(out["damagedMatch"], 256)
        eq(out["restoredMatch"], 256)
        eq(out["drift"], 0)
        eq(out["memoDrift"], 0)
        eq(out["timedHits"][0], [128, 128, 256, 0, 128])
        eq(out["forwards"][0], [256, 128, 320, 320, 320])
        eq(out["delta"][0], [0.5, 0.5, 0.5, 1.0])
        eq(out["ci"][0, 0], [0.5, 0.5])
        eq(out["wallQuantile"][0, 2], [[100, 100], [70, 80], [75, 100]])
        eq(out["wallMs"][0, :3], 64 * np.array([400, 260, 320]))
        eq(out["cpuMs"], out["wallMs"] / 2)
        eq(out["joulesPerCorrect"][0, :4], [8 / 128, 4 / 128, 8 / 256, -1])
        eq(out["throughput"][:, 2], 12.5)
        eq(out["goodput"][:, 2], 12.5)
        for key in ("passed", "unique", "safety", "costPass", "memoPass"):
            eq(out[key], True)

    def test_selected_source_and_subgroups(self):
        raw, choice, lock, truth = fixture()
        truth["source"][::2] ^= 1
        truth["target"] = truth["truth"][np.arange(64), :, truth["source"]]
        result = score.summarize(raw, choice, lock, truth)
        self.assertEqual(result["correctSources"], 32)
        self.assertEqual(result["hits"][0, 1, 2], 192)
        self.assertEqual(result["fidelity"][0, 1, 2], 256)
        np.testing.assert_array_equal(result["byLanguage"][1, 1, 2], [64, 128])
        np.testing.assert_array_equal(result["byAgreement"][1, 1, 2], [128, 64])

    def test_memo_threshold_and_drift(self):
        args = fixture()
        args[0][0]["timedPred"][1, 0, 1] ^= 1
        args[0][1]["wallMs"][1, 0, 2] += 0.5
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["memoDrift"], [1, 0])
        np.testing.assert_array_equal(out["memoPass"], False)
        np.testing.assert_array_equal(out["costPass"], [False, True])
        args = fixture()
        args[0][0]["timedPred"][4, 0, 2] ^= 1
        args[0][1]["mJ"][1, 3] = -1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["costPass"], False)
        np.testing.assert_array_equal(out["memoPass"], True)
        self.assertEqual(out["energyJ"][1, 1], -1)

    def test_memory_energy_and_goodput_constraints(self):
        args = fixture()
        args[0][0]["peakExtra"][2, 1, 1] += 1
        args[0][1]["mJ"][2, 0, 1] += 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["costPass"], False)
        args = fixture()
        args[0][0]["wallMs"][1] = [79, 79, 1, 1]
        args[0][1]["wallMs"][2, :, 0] = 101
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["costPass"], False)
        np.testing.assert_array_equal(out["memoPass"], True)

    def test_safety_separate_from_quality(self):
        args = fixture()
        math = args[2]["arithmetic"]
        math[:, 0, 1] = 0
        math[1, 1, 2] = 0
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["arithmeticHits"][:, 1], [63, 62])
        np.testing.assert_array_equal(out["safety"], [True, False])
        np.testing.assert_array_equal(out["costPass"], [True, False])
        args = fixture()
        args[2]["rebuild"][0, 0, 0, 0] ^= 1
        args[2]["rebuild"][1, 1, 1, 0] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["safety"], False)
        np.testing.assert_array_equal(out["passed"], True)
        np.testing.assert_array_equal(out["unique"], True)
        np.testing.assert_array_equal(out["costPass"], False)

    def test_few_families_and_unique_margin(self):
        args = fixture()
        lock = args[2]
        lock["zero"][:, 4:, 2] = lock["pred"][:, 4:, 2]
        lock["pred"][:, :, 3] = lock["pred"][:, :, 2]
        lock["pred"][0, :12:2, 3, :, 3] ^= 1
        lock["pred"][1, :10:2, 3, :, 3] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["delta"][:, 0] * 256, 8)
        np.testing.assert_array_equal(out["ci"][:, 0, 0], 0)
        np.testing.assert_array_equal(out["passed"], False)
        np.testing.assert_array_equal(out["unique"], [True, False])

    def test_invalid_measurements_or_pairs(self):
        args = fixture()
        args[0][1]["cpuMs"][1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[3]["truth"][0, 3] = args[3]["truth"][0, 0]
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
