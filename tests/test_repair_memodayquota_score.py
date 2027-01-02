"""Synthetic checks of quotas, paired differences and route-specific costs."""

import unittest

import numpy as np
import rtm_repair_memodayquota_score as score
from rtm_repair_memodayquota_policy import allocate


def routes(uncertain):
    return allocate(np.tile([0, 1, 0], (64, 2, 1)), uncertain)


def fixture():
    p = np.arange(64)
    group = p % 2
    reports = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (64, 1, 1))
    target = reports[p, :, group]
    truth = {"source": group, "truth": reports, "target": target}
    seq = np.random.default_rng(22).permuted(np.tile(np.arange(4), (64, 1)), axis=1)
    ep = {"choice": group.copy(), "sequence": seq}
    expected = np.take_along_axis(target, seq, axis=1)
    pred = np.broadcast_to(expected, (2, 6, 64, 4)).copy()
    same = (seq == 0) | (seq == 3)
    pred[:, 0, 1::2] ^= ~same[1::2]
    pred[:, 2, ::2] ^= same[::2]
    pred[:, 3] = pred[:, 0]
    pred[:, 4] ^= 1

    def panel():
        wall = np.full((6, 64, 4), 10.0)
        wall[2, ::2] = 20
        wall[2, 1::2] = 8
        return {"wallMs": wall, "tokens": wall.astype(np.int64) * 3}

    return routes(group), ep, [panel(), panel()], {"pred": pred}, truth


class QuotaTests(unittest.TestCase):
    def test_quota_and_expected_totals(self):
        out = score.summarize(*fixture())
        eq = np.testing.assert_array_equal
        eq(out["groupN"], [32, 32])
        eq(out["correctSources"], [32, 32])
        eq(out["quota"][4:7], out["quota"][7:])
        eq(out["quota"][4], [32, 32, 0, 0])
        eq(out["hits"][0], [192, 192, 192, 0, 256, 192, 128, 192, 192, 96])
        eq(out["hits"], out["fidelity"])
        eq(out["byGroupAgreement"][0, 0], [[64, 64], [64, 0]])
        eq(out["byAgreement"][0, 1], [64, 128])
        eq(out["byGroup"][0, 7], [96, 96])
        eq(out["wallMs"][0, [0, 1, 4, 7]], [2560, 3584, 2304, 3072])
        eq(out["tokens"], out["wallMs"] * 3)
        self.assertEqual(out["goodput"][0, 7], 62.5)
        eq(out["delta"][0], [0.25, 0.25, 0.25, 0.5])
        eq(out["ci"][0, 0], [0.25, 0.25])
        eq(out["passed"], True)
        eq(out["unique"], True)

    def test_source_fidelity_and_execution_order(self):
        args = fixture()
        args[1]["choice"][1:17:2] ^= 1
        out = score.summarize(*args)
        np.testing.assert_array_equal(out["sourceRate"], [1, 0.75])
        self.assertEqual(out["hits"][0, 4], 256)
        self.assertEqual(out["fidelity"][0, 4], 240)
        np.testing.assert_array_equal(out["fidelityByGroup"][0, 4], [128, 112])
        np.testing.assert_array_equal(out["fidelityByAgreement"][0, 4], [128, 112])

    def test_exact_three_hit_and_one_percent_thresholds(self):
        args = fixture()
        pred = args[3]["pred"]
        pred[:, 0] = pred[:, 2] = pred[:, 3] = pred[:, 1]
        pred[:, 0, 1:13:2, 0] ^= 1
        for row in args[2]:
            row["wallMs"][:] = 100
            row["wallMs"][2, ::2] -= 47 / 64
        args[2][1]["wallMs"][2, 0, 0] -= 0.5
        out = score.summarize(*args)
        self.assertEqual(out["wallMs"][0, 4], 25600)
        self.assertEqual(out["wallMs"][0, 7], 25553)
        np.testing.assert_array_equal(out["delta"][:, 0], 3 / 256)
        np.testing.assert_array_equal(out["passed"], [True, False])
        np.testing.assert_array_equal(out["unique"], False)

    def test_one_family_can_disappear_under_paired_resampling(self):
        args = fixture()
        pred = args[3]["pred"]
        pred[:, 0] = pred[:, 2] = pred[:, 1]
        pred[:, 0, 1] ^= 1
        pred[:, 2, 0] ^= 1
        out = score.summarize(*args)
        self.assertEqual(out["delta"][0, 0], 4 / 256)
        self.assertEqual(out["ci"][0, 0, 0], 0)
        np.testing.assert_array_equal(out["passed"], False)

    def test_empty_group_and_fractional_expectations(self):
        _, *args = fixture()
        out = score.summarize(routes(np.zeros(64, dtype=np.int64)), *args)
        np.testing.assert_array_equal(out["sourceRate"], [1, -1])
        np.testing.assert_array_equal(out["hits"][:, 4:], 192)
        np.testing.assert_array_equal(out["passed"], False)
        pred = args[2]["pred"]
        pred[:, 2, 1, 0] ^= 1
        out = score.summarize(routes(np.arange(64) == 0), *args)
        self.assertEqual(out["hits"][0, 7], 192 - 1 / 64)
        np.testing.assert_array_equal(out["quota"][7], [63, 1, 0, 0])

    def test_invalid_route_sequence_and_measurements(self):
        args = fixture()
        args[0]["weights"][4, 1, 0] = 0.5
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[1]["sequence"][1] = 0
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[2][0]["wallMs"][2, 5, 0] = np.nan
        with self.assertRaises(ValueError):
            score.summarize(*args)


if __name__ == "__main__":
    unittest.main()
