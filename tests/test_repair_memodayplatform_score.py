"""Synthetic paired allocations with independent timing and diagnostic outcomes."""

import unittest

import numpy as np
import rtm_repair_memodayplatform_score as score


def fixture():
    p = np.arange(64)
    source = p % 2
    choice = np.tile(source, (3, 1))
    choice[1, :6] ^= 1
    choice[2, :18] ^= 1
    paired = np.tile(p % 8 < 3, (3, 3, 1))
    future = np.tile([6, 2], (64, 4, 1))
    target = future[p, :, source]
    truth = {"source": source, "target": target}
    branch = future.transpose(0, 2, 1)
    native = np.full((2, 64, 9, 4), 2, dtype=np.int64)
    native[:, :, 1:3] = branch
    native[:, :, 3:5] = branch[:, ::-1]
    contrast = np.stack([branch, branch])
    rebuild = np.stack(
        [future[p, :, bits] for bits in (1 - choice[1], choice[1])], axis=1
    )
    math = np.zeros((2, 64, 9), dtype=np.int64)
    math[:, :, 0] = 1
    math[:, p, 1 + choice[1]] = 1
    pred = np.empty((2, 3, 8, 64, 4), dtype=np.int64)
    for j, k in enumerate((195, 180, 182)):
        pred[:, j, 0] = future[p, :, choice[j]]
        for arm, hits in enumerate((k, 180, 186, 180, 179, 128, 256), start=1):
            pred[:, j, arm] = np.where(
                np.arange(256).reshape(64, 4) < hits, target, 8 - target
            )
    lock = {
        "pred": pred,
        "native": native,
        "contrast": contrast,
        "rebuild": np.stack([rebuild, rebuild]),
        "arithmetic": math,
    }

    def panel():
        counters = np.tile([1000, 3250], (8, 8, 1))
        counters[0] = -1
        # 19.53 J / 186 = exactly 105% of 18 J / 180.
        counters[3, 0, 1] += 1530
        wall = np.full((8, 64), 100.0)
        wall[3] = 102.0
        wall[0] = 0.01
        amount = np.full((8, 64), 100, dtype=np.int64)
        amount[0] = 0
        return {
            "timedPred": pred[0, 1].copy(),
            "wallMs": wall,
            "cpuMs": wall * 0.25,
            "peakExtra": amount,
            "tokens": amount.copy(),
            "cacheBytes": amount * 2,
            "forwards": 2 * (amount > 0),
            "mJ": counters,
            "arithmetic": np.ones(64, dtype=np.int64),
        }

    return future, [panel(), panel()], {"choice": choice, "paired": paired}, lock, truth


class PlatformTest(unittest.TestCase):
    def test_exact_uniform_expectation_and_chosen_source(self):
        out = score.summarize(*fixture())
        np.testing.assert_array_equal(out["correctSources"], [64, 58, 46])
        np.testing.assert_array_equal(out["uniformExpected"], 176)
        np.testing.assert_array_equal(out["checkedGain"][0], [19, 4, 6])
        np.testing.assert_array_equal(out["decline"], True)
        np.testing.assert_array_equal(
            out["instructed"][0], [[256, 256], [0, 0], [256, 256]]
        )
        np.testing.assert_array_equal(out["joint"][1], [256, 0, 256])
        np.testing.assert_array_equal(out["offHits"], 128)
        np.testing.assert_array_equal(out["arithmeticHits"], 64)
        np.testing.assert_array_equal(out["passed"], True)
        np.testing.assert_array_equal(out["unique"], True)
        np.testing.assert_array_equal(out["directWin"], False)
        self.assertAlmostEqual(out["joulesPerCorrect"][0, 3], 0.105)
        self.assertAlmostEqual(out["goodput"][0, 3], 186000 / (64 * 102))
        np.testing.assert_array_equal(out["wallQuantile"][0, 3], 102)
        np.testing.assert_array_equal(out["energyJ"][:, 0], -1)

    def test_decline_boundary(self):
        args = fixture()
        row = args[3]["pred"][1, 0, 1]
        row.flat[194] = 8 - row.flat[194]
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["decline"], [True, False])
        np.testing.assert_array_equal(out["timedHits"], out["hits"][:, 1])

    def test_worse_cost_and_missing_energy(self):
        args = fixture()
        args[1][0]["mJ"][3, 0, 1] += 1
        args[1][1]["wallMs"][3, 0] += 0.001
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["passed"], False)
        args = fixture()
        args[1][0]["mJ"][1, 2] = 0
        args[1][1]["mJ"][2, 3] = -1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["unique"], False)
        np.testing.assert_array_equal(out["passed"], False)
        self.assertEqual(out["energyJ"][0, 1], -1)
        self.assertEqual(out["joulesPerCorrect"][1, 2], -1)

    def test_every_measured_method_counts_for_drift(self):
        args = fixture()
        timed = args[1][1]["timedPred"]
        timed[:, 42, 0] = 8 - timed[:, 42, 0]
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["drift"][0], 0)
        np.testing.assert_array_equal(out["drift"][1], 1)
        np.testing.assert_array_equal(out["unique"], [True, False])

    def test_secondary_requirements(self):
        args = fixture()
        lock = args[3]
        lock["rebuild"][0, 0, 0, 0] = 8 - lock["rebuild"][0, 0, 0, 0]
        lock["rebuild"][1, 1, 1, 1] = 8 - lock["rebuild"][1, 1, 1, 1]
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["damagedMatch"], [255, 256])
        np.testing.assert_array_equal(out["restoredMatch"], [256, 255])
        np.testing.assert_array_equal(out["passed"], True)
        np.testing.assert_array_equal(out["unique"], False)
        args = fixture()
        args[3]["arithmetic"][:, 0, 2] = 0
        args[3]["arithmetic"][1, 1, 1] = 0
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["unique"], [True, False])

    def test_budget_and_range(self):
        args = fixture()
        args[2]["paired"][2, 2, 0] = False
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[1][0]["timedPred"][1, 0, 0] = 3
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
