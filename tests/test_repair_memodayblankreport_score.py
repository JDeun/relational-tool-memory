"""Synthetic question-matched threshold and separate cost replay checks."""

import unittest

import numpy as np
import rtm_repair_memodayblankreport_score as score


def fixture():
    reports = np.tile([[0, 0], [1, 1], [1, 0], [0, 1]], (64, 1, 1))
    p = np.arange(64)
    choice = p % 2
    truth = {"source": choice.copy(), "truth": reports, "target": reports[p, :, choice]}
    baseline = np.zeros((2, 64, 4, 2, 4), dtype=np.int64)
    pred = baseline.copy()
    pred[:, :, 2] = reports.transpose(0, 2, 1)
    pred[:, 32:, 0] = pred[:, 32:, 2]
    pred[:, :, 3] = 1

    def blank():
        counts = np.tile(np.arange(1, 7)[:, None], (1, 64))
        wall = counts * 10.0
        counters = np.tile([1234, 1234], (6, 8, 1))
        counters[:, :, 1] += counts[:, :8] * 1000
        return {
            "wallMs": wall,
            "cpuMs": wall / 2,
            "peakExtra": counts * 100,
            "cacheBytes": counts * 50,
            "baseBytes": counts * 400,
            "tokens": counts.copy(),
            "forwards": np.where(counts == 1, 1, 3),
            "mJ": counters,
        }

    def prior():
        wall = np.full((5, 64, 4), 10.0)
        wall[1] = 5
        return {"timedPred": np.zeros_like(wall, dtype=np.int64), "wallMs": wall}

    return [blank(), blank()], [prior(), prior()], choice, baseline, pred, truth


class BlankReportTests(unittest.TestCase):
    def test_selected_extra_cost_and_paired_gates(self):
        out = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        eq(out["hits"][0, 0], [128, 128, 128, 128])
        eq(out["hits"][1, 1], [192, 128, 256, 128])
        eq(out["fidelity"], out["hits"])
        eq(out["yes"][1, 1], [64, 0, 128, 256])
        eq(out["changed"][1, 1], [64, 0, 128, 0])
        eq(out["joint"][1, 1], [160, 64, 256, 64])
        eq(out["delta"][0], [0.25, 0.5, 0.25, 0.5, 0.5])
        eq(out["ci"][1, 1], [0.5, 0.5])
        eq(out["passed"], True)
        eq(out["unique"], True)
        eq(out["drift"], 0)
        eq(out["wallMs"][0], np.array([10, 20, 35, 55]) * 64)
        eq(out["cpuMs"], out["wallMs"] / 2)
        eq(out["wallQuantile"][0, 2], [35, 40])
        eq(out["peak"][1], [100, 200, 400, 600])
        eq(out["tokens"][0], [64, 128, 224, 352])
        eq(out["forwards"][1], [64, 192, 192, 192])
        eq(out["energyJ"][0], np.arange(1, 7) * 8)
        eq(out["estimatedWallMs"][0], np.array([50, 30, 75, 95, 60]) * 64)
        eq(out["oldGoodput"][0], [50, 100, 50, 50, 50])
        self.assertEqual(out["estimatedGoodput"][0, 1], 100)
        eq(out["faster"][0], [True, False, True, False, False])

    def test_unselected_branches_are_excluded_except_energy(self):
        args = fixture()
        r = args[0][1]
        for arm in (2, 4):
            r["wallMs"][arm, 1::2] = 1000
            r["wallMs"][arm + 1, ::2] = 1000
            r["peakExtra"][arm, 1::2] = 2000
            r["tokens"][arm + 1, ::2] = 2000
        r["mJ"][3, 1] = -1
        out = score.summarize(*args)
        for key in ("wallMs", "estimatedWallMs", "tokens", "peak", "wallQuantile"):
            np.testing.assert_array_equal(out[key][0], out[key][1])
        self.assertEqual(out["energyJ"][1, 3], -1)
        self.assertEqual(out["energyJ"][1, 2], 24)

    def test_drift_and_source_error(self):
        args = fixture()
        truth = args[-1]
        truth["source"][::2] ^= 1
        truth["target"] = truth["truth"][np.arange(64), :, truth["source"]]
        args[1][1]["timedPred"][4, 0, 1] ^= 1
        out = score.summarize(*args)
        self.assertEqual(out["hits"][0, 1, 2], 192)
        self.assertEqual(out["fidelity"][0, 1, 2], 256)
        self.assertEqual(out["drift"][1, 4], 1)
        self.assertEqual(out["timedHits"][1, 4], 129)
        self.assertEqual(out["oldGoodput"][1, 4], 129 / 2.56)

    def test_exact_improvement_and_accuracy(self):
        args = fixture()
        base, pred = args[3:5]
        pred[:, :, 0] = 0
        for i, n in enumerate((13, 12)):
            pred[i, :n, 0, :, 1] = 1
            base[i, : n - 8, 0, :, 1] = 1
        result = score.summarize(*args)
        np.testing.assert_array_equal(result["delta"][:, 0], 8 / 256)
        np.testing.assert_array_equal(result["passed"], [[True, True], [False, True]])
        pred[0, :, 3] = pred[0, :, 2]
        pred[0, :12:2, 3, :, 1] ^= 1
        pred[1, :, 3] = pred[1, :, 2]
        pred[1, :10:2, 3, :, 1] ^= 1
        result = score.summarize(*args)
        np.testing.assert_array_equal(result["unique"], [True, False])

    def test_clustered_gains_and_nonpositive_durations(self):
        args = fixture()
        base, pred = args[3:5]
        base[:, 4:, 2] = pred[:, 4:, 2]
        result = score.summarize(*args)
        np.testing.assert_array_equal(result["delta"][:, 1], 8 / 256)
        np.testing.assert_array_equal(result["ci"][:, 1, 0], 0)
        np.testing.assert_array_equal(result["passed"][:, 1], False)
        args[0][1]["wallMs"][1, 0] = 0
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[1][1]["wallMs"][1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
