"""Synthetic paired readout and selected-source calibration checks."""

import unittest

import numpy as np
import rtm_repair_memodayridgegate_score as score


def fixture():
    reports = np.tile([[0, 0], [1, 1], [1, 0], [0, 1]], (64, 1, 1))
    p = np.arange(64)
    choice = p % 2
    target = reports[p, :, choice]
    truth = {"source": choice.copy(), "truth": reports, "target": target}
    baseline = np.zeros((2, 64, 8, 2, 4), dtype=np.int64)
    pred = np.zeros((2, 64, 4, 4, 4), dtype=np.int64)
    pred[:, :, :, 2] = target[:, None]
    pred[:, :, 1, 2, 0] ^= 1
    pred[:, :, 3, 2, 1] ^= 1
    group = np.repeat([0, 1, 2], [16, 16, 32])
    weights = np.array([0.75, 0.25, 0.875])[group]
    lock = {"pred": pred, "group": group, "w": weights}
    return lock, choice, baseline, truth


class RidgeGateTests(unittest.TestCase):
    def test_all_nine_contrasts_and_matched_paths(self):
        out = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        eq(out["fixedHits"], 128)
        eq(out["hits"][0, :, 2], [256, 192, 256, 192])
        eq(out["hits"], out["fidelity"])
        eq(out["yes"][0, :, 2], [128, 192, 128, 64])
        eq(out["byGroup"][0, 2, 2], [64, 64, 128])
        eq(out["byAgreement"][0, 1, 2], [64, 128])
        eq(out["byLanguage"][1, 1, 2], [96, 96])
        eq(out["delta"][0], [0.5, 0.25, 0.25, *([0.5] * 6)])
        eq(out["ci"][..., 0], out["delta"])
        eq(out["ci"][..., 1], out["delta"])
        for name in ("passed", "trustPass", "unique"):
            eq(out[name], True)

    def test_brier_per_policy_and_wrong_source(self):
        lock, choice, baseline, truth = fixture()
        truth["source"][:16:2] ^= 1
        truth["source"][16:32] ^= 1
        truth["target"] = truth["truth"][np.arange(64), :, truth["source"]]
        baseline[:, :, 2] = truth["truth"].transpose(0, 2, 1)
        out = score.summarize(lock, choice, baseline, truth)
        eq = np.testing.assert_array_equal
        eq(out["groupN"], [16, 16, 32])
        eq(out["correctSources"], [8, 0, 32])
        eq(out["sourceRate"], [0.5, 0, 1])
        eq(out["meanWeight"], [0.75, 0.25, 0.875])
        eq(out["brier"], [0.1015625, 0.375, 0.25])
        eq(
            out["brierByGroup"],
            [
                [0.3125, 0.5, 0.25],
                [0.0625, 1, 0.25],
                [0.015625, 0, 0.25],
            ],
        )
        eq(out["hits"][:, 0, 2], 208)
        eq(out["fixedHits"][:, 2], 208)
        eq(out["fidelity"][:, 0, 2], 256)
        eq(out["byLanguage"][0, 0, 2], [96, 112])
        eq(out["byAgreement"][0, 0, 2], [128, 80])
        eq(out["passed"], False)

    def test_primary_threshold_and_clustered_gain(self):
        args = fixture()
        pred, base = args[0]["pred"], args[2]
        pred[:, :, 0, 2] = 0
        for i, n in enumerate((13, 12)):
            pred[i, :n, 0, 2, 1] = 1
            base[i, : n - 8, 2, :, 1] = 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["hits"][:, 0, 2], [141, 140])
        np.testing.assert_array_equal(out["delta"][:, 0], 8 / 256)
        np.testing.assert_array_equal(out["passed"], [True, False])
        args = fixture()
        args[2][:, :, 2] = args[3]["truth"].transpose(0, 2, 1)
        args[2][:, :2, 2] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["delta"][:, 0], 8 / 256)
        np.testing.assert_array_equal(out["ci"][:, 0, 0], 0)
        np.testing.assert_array_equal(out["passed"], False)

    def test_trust_and_unique_have_separate_boundaries(self):
        args = fixture()
        pred = args[0]["pred"]
        pred[:, :, 1, 2] = pred[:, :, 2, 2]
        pred[0, :8:2, 1, 2, 0] ^= 1
        pred[1, :6:2, 1, 2, 0] ^= 1
        for model, variant in ((0, 0), (1, 2)):
            pred[model, :, variant, 3] = pred[model, :, variant, 2]
            pred[model, :10:2, variant, 3, 0] ^= 1
        pred[0, :, 2, 0] = pred[0, :, 2, 2]
        pred[0, :12:2, 2, 0, 1] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["delta"][:, 1] * 256, [4, 3])
        np.testing.assert_array_equal(out["trustPass"], [True, False])
        np.testing.assert_array_equal(out["unique"], [[False, True], [True, False]])

    def test_empty_group_and_invalid_probabilities(self):
        args = fixture()
        args[0]["group"][:] = 0
        result = score.summarize(*args)
        np.testing.assert_array_equal(result["sourceRate"], [1, -1, -1])
        np.testing.assert_array_equal(result["brierByGroup"][1:], -1)
        np.testing.assert_array_equal(result["byGroup"][..., 1:], 0)
        for invalid in (np.nan, -0.001, 1.001):
            args[0]["w"][0] = invalid
            with self.assertRaises(ValueError):
                score.summarize(*args)
        args = fixture()
        args[0]["group"][5] = 3
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
