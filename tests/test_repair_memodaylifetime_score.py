"""Synthetic checks for execution order, lifetime costs, and exact thresholds."""

import unittest

import numpy as np
import rtm_repair_memodaylifetime_score as score


def fixture():
    reports = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (64, 1, 1))
    p = np.arange(64)
    sequence = np.random.default_rng(23).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )
    source = p % 2
    target = reports[p, :, source]
    ep = {"choice": source.copy(), "sequence": sequence}
    truth = {"source": source, "truth": reports, "target": target}
    expected = np.take_along_axis(target, sequence, axis=1)
    pred = np.broadcast_to(expected, (2, 6, 64, 4)).copy()
    pred[:, 0, :, 0] ^= 1
    pred[:, 5, 0, :2] ^= 1

    def panel(answers):
        wall = np.full((6, 64, 4), 100.0)
        wall[0] = 105
        wall[2] = [104, 72, 72, 72]
        wall[5] = 80
        sizes = np.full(wall.shape, 100, dtype=np.int64)
        sizes[[0, 2], :, 0] = 105
        mj = np.tile([1000, 2000], (6, 8, 1))
        mj[2, :, 1] = 1850
        return {
            "pred": answers.copy(),
            "wallMs": wall,
            "cpuMs": wall / 2,
            "peakExtra": sizes,
            "cacheBytes": sizes * 2,
            "storageBytes": sizes * 3,
            "baseBytes": sizes * 4,
            "reserved": sizes * 5,
            "tokens": sizes * 6,
            "forwards": np.ones_like(sizes),
            "mJ": mj,
        }

    return [panel(a) for a in pred], ep, {"pred": pred}, truth


class LifetimeTests(unittest.TestCase):
    def test_first_request_included_and_exact_thresholds(self):
        result = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        eq(result["hits"][0], [192, 256, 256, 256, 256, 254])
        eq(result["drift"][0], [64, 0, 0, 0, 0, 2])
        eq(result["rawDrift"], 0)
        eq(result["fidelity"], result["hits"])
        eq(result["wallQuantile"][0, 2], [[104, 104], [72, 72], [72, 104]])
        eq(result["cumulativeMs"][0, 2], 64 * np.array([104, 176, 248, 320]))
        eq(result["wallMs"], result["cumulativeMs"][..., -1])
        eq(result["cpuMs"], result["wallMs"] / 2)
        eq(result["peak"][:, 2], 105)
        eq(result["reservedPeak"][:, 2], 525)
        eq(result["forwards"], 256)
        eq(result["throughput"][:, 2], 12.5)
        eq(result["goodput"][:, 2], 12.5)
        eq(result["energyJ"][:, 2], 6.8)
        eq(result["joulesPerCorrect"][:, 2], 6.8 / 256)
        np.testing.assert_allclose(result["ci"], 0.2)
        np.testing.assert_allclose(result["savings"][:, 2], 0.2)
        for k in ("passed", "fusedPass", "directWin"):
            eq(result[k], True)

    def test_true_and_selected_sources_diverge(self):
        raw, ep, lock, truth = fixture()
        ep["choice"][:19] ^= 1
        out = score.summarize(raw, ep, lock, truth)
        self.assertEqual(out["correctSources"], 45)
        self.assertEqual(out["hits"][0, 2], 256)
        self.assertEqual(out["fidelity"][0, 2], 256 - 38)
        np.testing.assert_array_equal(out["target"], truth["target"])

    def test_distinct_prediction_gates(self):
        raw, ep, lock, truth = fixture()
        for i, arm, index in [(0, 2, 0), (1, 5, 2)]:
            lock["pred"][i, arm, 0, index] ^= 1
            raw[i]["pred"][arm, 0, index] ^= 1
        lock["pred"][1, 0] = raw[1]["pred"][0] = raw[1]["pred"][2]
        result = score.summarize(raw, ep, lock, truth)
        np.testing.assert_array_equal(result["passed"], [False, True])
        np.testing.assert_array_equal(result["fusedPass"], [True, False])
        np.testing.assert_array_equal(result["directWin"], [True, False])

    def test_missing_energy_and_zero_correct_count(self):
        raw, ep, lock, truth = fixture()
        raw[0]["mJ"][2, 0] = [-1, -1]
        raw[1]["mJ"][2, 7, 1] += 1
        lock["pred"][1, 0] = raw[1]["pred"][0] = 1 - raw[1]["pred"][1]
        out = score.summarize(raw, ep, lock, truth)
        self.assertEqual(out["energyJ"][0, 2], -1)
        self.assertEqual(out["joulesPerCorrect"][1, 0], -1)
        np.testing.assert_array_equal(out["passed"], False)
        np.testing.assert_array_equal(out["directWin"], False)
        np.testing.assert_array_equal(out["fusedPass"], True)

    def test_paired_ratio_and_independent_model_gates(self):
        args = fixture()
        # A single unusually slow bilingual family drives all apparent savings.
        wall = args[0][0]["wallMs"]
        wall[2] = wall[1]
        wall[1, :2] = 1000
        args[0][1]["peakExtra"][2, 0, 0] += 1
        out = score.summarize(*args)
        self.assertGreater(out["savings"][0, 2], 0.2)
        self.assertEqual(out["ci"][0, 0], 0)
        np.testing.assert_array_equal(out["passed"], False)
        np.testing.assert_array_equal(out["directWin"], [True, False])

    def test_p95_gate_and_fused_slowdown(self):
        args = fixture()
        args[0][0]["wallMs"][2] = [106, 70, 70, 70]
        args[0][1]["wallMs"][5, 0, 0] += 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["passed"], [False, True])
        np.testing.assert_array_equal(out["fusedPass"], [True, False])
        np.testing.assert_array_equal(out["directWin"], [False, True])

    def test_invalid_sequence_prediction_or_time(self):
        args = fixture()
        args[1]["sequence"][0] = 0
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[0][1]["pred"][2, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[0][0]["wallMs"][2, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
