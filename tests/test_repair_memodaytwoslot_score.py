"""Synthetic slot addressing, cross-task changes and restoration tests."""

import unittest

import numpy as np
import rtm_repair_memodaytwoslot_score as score


def fixture():
    p = np.arange(64)
    choice = (p % 2) ^ (p >= 32)
    reports = np.tile([[0, 0], [1, 1], [1, 0], [0, 1]], (64, 1, 1))
    target = reports[p, :, choice]
    truth = {"source": choice.copy(), "truth": reports, "target": target}
    pred = np.zeros((2, 64, 5, 4, 4), dtype=np.int64)
    route = np.zeros((2, 32, 20, 2), dtype=np.int64)
    for code in range(4):
        a, b = divmod(code, 2)
        own = np.where(p < 32, a, b)
        other = np.where(p < 32, b, a)
        pred[:, :, 0, code] = reports[p, :, own]
        pred[:, :, 3, code] = reports[p, :, other]
        for index in (code, 4 + code):
            route[:, :, index] = (a, b)
    common = pred.copy()
    common[:, :, 2] = common[:, :, 0]
    flipped = reports[p, :, choice ^ (p < 32)]
    rebuilt = np.stack((target, flipped, target), axis=1)
    codes = np.tile(2 * choice[:32] + choice[32:], 2)
    labels = (3 * p + 1) % 8
    math = np.zeros((2, 64, 20), dtype=np.int64)
    for k in (16, codes, 4 + codes):
        math[:, p, k] = labels
    lock = {
        "pred": pred,
        "common": common,
        "rebuild": np.stack([rebuilt] * 2),
        "arithmetic": math,
        "route": route,
    }
    raw = [{"arithmetic": labels.copy()} for _ in range(2)]
    direct = np.zeros((2, 64, 2, 4), dtype=np.int64)
    return raw, choice, lock, direct, truth


class TwoSlotTests(unittest.TestCase):
    def test_swap_changes_only_conflicting_reports(self):
        out = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        eq(out["hits"][0], [256, 128, 128, 128, 128, 128])
        eq(out["commonHits"][0], [256, 128, 256, 128, 128])
        eq(out["hits"], out["fidelity"])
        eq(out["commonHits"], out["commonFidelity"])
        eq(out["opposite"][0, [0, 3]], [512, 256])
        eq(out["joint"][1, [0, 3]], [512, 256])
        eq(out["conflictJoint"][0, [0, 3]], [256, 0])
        eq(out["otherChanged"][1, [0, 3]], [0, 256])
        eq(out["routeHits"], 256)
        eq(out["sportsChanged"], 0)
        eq(out["observedMatch"], 256)
        eq(out["flipMatch"], 256)
        eq(out["restoredMatch"], 256)
        eq(out["arithmeticHits"], 64)
        eq(out["delta"], 0.5)
        eq(out["ci"], 0.5)
        eq(out["passed"], True)
        eq(out["unique"], True)

    def test_restore_is_relative_to_rebuilt_observed(self):
        args = fixture()
        rebuilt = args[2]["rebuild"]
        rebuilt[0, 32, 0, 0] ^= 1
        rebuilt[0, 32, 2, 0] ^= 1
        rebuilt[1, 33, 1, 1] ^= 1
        rebuilt[1, 34, 2, 2] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["observedMatch"], [255, 256])
        np.testing.assert_array_equal(out["flipMatch"], [256, 255])
        np.testing.assert_array_equal(out["restoredMatch"], [256, 255])
        np.testing.assert_array_equal(out["sportsChanged"], [1, 1])
        np.testing.assert_array_equal(out["passed"], [True, False])

    def test_route_and_cross_slot_thresholds(self):
        args = fixture()
        route = args[2]["route"]
        route[0, :8, 0, 0] ^= 1
        route[1, :9, 1, 1] ^= 1
        route[0, :, 4:8] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["routeHits"], [[248, 0], [247, 256]])
        np.testing.assert_array_equal(out["passed"], [True, False])
        args = fixture()
        pred = args[2]["pred"]
        pred[0, :5, 0, 0, 0] ^= 1
        pred[1, 32:38, 0, 0, 0] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["otherChanged"][:, 0], [5, 6])
        np.testing.assert_array_equal(out["passed"], [True, False])

    def test_opposite_gap_and_clustering_across_both_tasks(self):
        args = fixture()
        pred = args[2]["pred"]
        pred[:, :, 3] = pred[:, :, 0]
        pred[0, :24, 3, 1, 0] ^= 1
        pred[1, :23, 3, 1, 0] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["delta"][:, 0] * 512, [24, 23])
        np.testing.assert_array_equal(out["passed"], [True, False])
        pred[:, :, 3] = pred[:, :, 0]
        for i in (0, 1, 32, 33):
            pred[:, i, 3, 1:3, :3] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["delta"][:, 0] * 512, 24)
        np.testing.assert_array_equal(out["ci"][:, 0, 0], 0)
        np.testing.assert_array_equal(out["passed"], False)

    def test_arithmetic_and_unique_thresholds(self):
        args = fixture()
        math = args[2]["arithmetic"]
        math[:, 0, 1] = 0
        math[1, 1, 2] = 0
        direct = args[3]
        direct[:] = args[4]["truth"].transpose(0, 2, 1)
        direct[0, :12:2, :, 0] ^= 1
        direct[1, :10:2, :, 0] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["arithmeticHits"][:, 1], [63, 62])
        np.testing.assert_array_equal(out["passed"], [True, False])
        np.testing.assert_array_equal(out["unique"], [True, False])

    def test_wrong_source_and_invalid_slot_code(self):
        args = fixture()
        truth = args[-1]
        truth["source"][:32] ^= 1
        truth["target"] = truth["truth"][np.arange(64), :, truth["source"]]
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["hits"][:, 0], 192)
        np.testing.assert_array_equal(out["fidelity"][:, 0], 256)
        np.testing.assert_array_equal(out["commonHits"][:, 2], 192)
        np.testing.assert_array_equal(out["commonFidelity"][:, 2], 256)
        args[2]["route"][0, 2, 3, 1] = 2
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
