"""Synthetic route, contradictory reports, recovery and filter overhead checks."""

import unittest

import numpy as np
import rtm_repair_memodayvalve_score as score


def fixture():
    p = np.arange(64)
    choice = p % 2
    reports = np.tile([[0, 0], [1, 1], [1, 0], [0, 1]], (64, 1, 1))
    target = reports[p, :, choice]
    truth = {"source": choice.copy(), "truth": reports, "target": target}
    pred = np.zeros((2, 64, 10, 2, 4), dtype=np.int64)
    pred[:, :, 5] = reports.transpose(0, 2, 1)
    pred[:, :, 6] = 1
    pred[:, :, 8] = 1 - pred[:, :, 5]
    rebuild = np.stack((reports[p, :, 1 - choice], target), axis=1)
    route = np.tile([0, 0, 1, 0, 1, 0, 1], (2, 64, 1))
    route[:, :, 5:] = np.stack((1 - choice, choice), axis=1)
    labels = (p * 3 + 1) % 8
    math = np.zeros_like(route)
    for arm in (0, 1 + choice, 3 + choice):
        math[:, p, arm] = labels
    lock = {
        "pred": pred,
        "rebuild": np.stack([rebuild] * 2),
        "route": route,
        "arithmetic": math,
    }

    def panel():
        answers = np.zeros((5, 64, 4), dtype=np.int64)
        answers[2] = target
        answers[3] = 1
        wall = np.full((5, 64, 4), 100.0)
        wall[1] = 10
        wall[2] = [100, 80, 70, 70]
        size = np.full_like(answers, 100)
        size[1] = 50
        forwards = np.ones_like(answers)
        forwards[1:, :, 0] = 2
        mj = np.tile([1000, 2000], (5, 8, 1))
        mj[0, :, 1] = 1500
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


class ValveTests(unittest.TestCase):
    def test_gated_answers_and_direct_only_cost_comparison(self):
        out = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        eq(out["routeHits"], 128)
        eq(out["hits"][0, [2, 5, 8]], [128, 256, 0])
        eq(out["yes"][0, [2, 5, 6]], [0, 128, 256])
        eq(out["joint"][0, [2, 5, 8]], [64, 256, 0])
        eq(out["conflictJoint"][0, [2, 5, 8]], [0, 128, 0])
        eq(out["changed"][1, [2, 5, 8]], [0, 128, 128])
        eq(out["instructed"][:, 5], 256)
        eq(out["arithmeticHits"], 64)
        eq(out["delta"], 0.5)
        eq(out["ci"], 0.5)
        eq(out["drift"], 0)
        eq(out["timedHits"][0], [128, 128, 256, 128, 128])
        eq(out["wallQuantile"][0, 2], [[100, 100], [70, 80], [75, 100]])
        eq(out["filterDelta"][0], [17920, 90, 50, -37.5, -0.03125])
        eq(out["goodput"][:, 2], 12.5)
        for key in ("passed", "safety", "unique", "costPass"):
            eq(out[key], True)
        self.assertNotIn("memoDrift", out)
        self.assertNotIn("memoPass", out)

    def test_route_threshold_counts_only_copy_a_and_b(self):
        args = fixture()
        route = args[2]["route"]
        route[0, :4, 1] ^= 1
        route[1, :5, 2] ^= 1
        route[0, :, 3:5] ^= 1
        result = score.summarize(*args)
        np.testing.assert_array_equal(result["routeHits"], [[124, 0], [123, 128]])
        np.testing.assert_array_equal(result["passed"], [True, False])
        np.testing.assert_array_equal(result["unique"], True)

    def test_both_conflict_comparators_and_exact_advantage(self):
        for rival in (2, 8):
            args = fixture()
            pred = args[2]["pred"]
            pred[:, :, rival] = pred[:, :, 5]
            pred[0, :24:2, rival, :, 2] ^= 1
            pred[1, :22:2, rival, :, 2] ^= 1
            out = score.summarize(*args)
            np.testing.assert_array_equal(out["conflictJoint"][:, rival], [116, 117])
            np.testing.assert_array_equal(out["passed"], [True, False])

    def test_recovery_and_arithmetic_are_safety_requirements(self):
        args = fixture()
        rebuild = args[2]["rebuild"]
        rebuild[0, 0, 0, 0] ^= 1
        rebuild[1, 1, 1, 0] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["damagedMatch"], [255, 256])
        np.testing.assert_array_equal(out["restoredMatch"], [256, 255])
        for key in ("passed", "safety", "costPass"):
            np.testing.assert_array_equal(out[key], False)
        args = fixture()
        args[2]["arithmetic"][:, 0, 1] = 0
        args[2]["arithmetic"][1, 1, 2] = 0
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["arithmeticHits"][:, 1], [63, 62])
        np.testing.assert_array_equal(out["passed"], [True, False])
        np.testing.assert_array_equal(out["costPass"], [True, False])

    def test_independent_energy_and_drift_checks(self):
        args = fixture()
        args[0][0]["mJ"][1, 3] = -1
        args[0][1]["mJ"][0, 3] = -1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["costPass"], [True, False])
        self.assertEqual(out["filterDelta"][0, 4], -1)
        args = fixture()
        args[0][0]["timedPred"][4, 1, 0] ^= 1
        args[0][1]["mJ"][2, 0, 1] += 1
        out = score.summarize(*args)
        self.assertEqual(out["drift"][0, 4], 1)
        np.testing.assert_array_equal(out["costPass"], False)
        np.testing.assert_array_equal(out["passed"], True)

    def test_wrong_source_and_matched_method_threshold(self):
        raw, choice, lock, truth = fixture()
        truth["source"][::2] ^= 1
        truth["target"] = truth["truth"][np.arange(64), :, truth["source"]]
        out = score.summarize(raw, choice, lock, truth)
        self.assertEqual(out["correctSources"], 32)
        self.assertEqual(out["hits"][0, 5], 192)
        self.assertEqual(out["fidelity"][0, 5], 256)
        np.testing.assert_array_equal(out["byAgreement"][0, 5], [128, 64])
        np.testing.assert_array_equal(out["byLanguage"][1, 5], [64, 128])
        args = fixture()
        pred = args[2]["pred"]
        pred[:, :, 6] = pred[:, :, 5]
        pred[0, :12:2, 6, :, 0] ^= 1
        pred[1, :10:2, 6, :, 0] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["unique"], [True, False])

    def test_clustered_gains_and_invalid_routes(self):
        args = fixture()
        pred = args[2]["pred"]
        pred[:, :, 2] = pred[:, :, 5]
        pred[:, :2, 2] ^= 1
        # Drop conflict joint without changing the chosen instruction.
        pred[:, 2:22:2, 2, 1, 3] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["delta"][:, 0] * 256, 8)
        np.testing.assert_array_equal(out["ci"][:, 0, 0], 0)
        np.testing.assert_array_equal(out["passed"], False)
        args[2]["route"][0, 0, 0] = 2
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
