"""Synthetic paired blocks, exact break-even boundaries and energy validity."""

import unittest

import numpy as np
import rtm_repair_memodayreusecost_score as score


def fixture():
    target = np.tile([0, 1, 0, 1], (64, 1))

    def panel():
        wall = np.full((5, 64, 4), 100.0)
        wall[2] = [130, 80, 80, 80]
        pred = np.zeros((5, 64, 4), dtype=np.int64)
        pred[2] = target
        energy = np.tile([100, 1100], (5, 8, 1))
        energy[2, :, 1] = 2100
        return {"wallMs": wall, "timedPred": pred, "mJ": energy}

    return [panel(), panel()], target


class ReuseCostTests(unittest.TestCase):
    def test_constant_costs_and_equal_energy_per_correct(self):
        out = score.summarize(*fixture())
        expected = [30, -20, 256 / 23.68 - 5, 0]
        np.testing.assert_allclose(out["delta"][0], expected)
        np.testing.assert_array_equal(out["ci"][..., 0], out["delta"])
        np.testing.assert_array_equal(out["ci"][..., 1], out["delta"])
        np.testing.assert_array_equal(out["valid"], True)
        np.testing.assert_array_equal(out["extra"][1], [-1920, 8])
        np.testing.assert_array_equal(out["breakEven"], 3)
        np.testing.assert_array_equal(out["faster"], True)
        np.testing.assert_array_equal(out["efficient"], True)

    def test_crossing_at_four_is_not_a_measured_saving_on_tie(self):
        raw, target = fixture()
        raw[0]["wallMs"][2, :, 0] = 160
        raw[1]["wallMs"][2, :, 0] = 160.000001
        out = score.summarize(raw, target)
        np.testing.assert_array_equal(out["breakEven"], [4, 5])
        np.testing.assert_array_equal(out["faster"], False)
        np.testing.assert_array_equal(out["extra"][:, 0], [0.0, 0.000064])
        raw[0]["wallMs"][2, 0, 0] = 159.999999
        out = score.summarize(raw, target)
        self.assertEqual(out["breakEven"][0], 4)
        self.assertTrue(out["faster"][0])

    def test_permanent_crossing_and_nonnegative_later_cost(self):
        raw, target = fixture()
        raw[0]["wallMs"][2] = [70, 101, 101, 101]
        raw[1]["wallMs"][2] = [90, 100, 100, 100]
        out = score.summarize(raw, target)
        np.testing.assert_array_equal(out["breakEven"], [-1, 1])
        np.testing.assert_array_equal(out["faster"], False)
        raw[0]["wallMs"][2] = [101, 100, 100, 100]
        raw[1]["wallMs"][2] = [90, 99, 99, 99]
        out = score.summarize(raw, target)
        np.testing.assert_array_equal(out["breakEven"], [-1, 1])
        np.testing.assert_array_equal(out["faster"], [False, True])

    def test_timing_blocks_are_paired_and_backbones_share_draws(self):
        raw, target = fixture()
        for i, scale in enumerate((1, 2)):
            wall = raw[i]["wallMs"]
            wall[2] = wall[0]
            wall[2, :8, 1:] -= 20 * scale
            # Large offset shared between methods must cancel within the block.
            wall[:, 8:16] += 500
        out = score.summarize(raw, target)
        np.testing.assert_array_equal(out["delta"][:, 1], [-2.5, -5])
        np.testing.assert_array_equal(out["ci"][1, 1], 2 * out["ci"][0, 1])
        np.testing.assert_array_equal(out["ci"][:, 1, 1], 0)
        np.testing.assert_array_equal(out["ci"][:, 0], 0)
        np.testing.assert_array_equal(out["faster"], False)

    def test_invalid_energy_and_undefined_resampled_denominator(self):
        raw, target = fixture()
        raw[0]["mJ"][0, 3] = -1
        # Full sample has correct direct answers. Some draws have none.
        raw[1]["timedPred"][0, 8:] = 1 - target[8:]
        out = score.summarize(raw, target)
        np.testing.assert_array_equal(out["valid"][:, 3], False)
        np.testing.assert_array_equal(out["valid"][:, :3], True)
        np.testing.assert_array_equal(out["delta"][:, 3], 0)
        np.testing.assert_array_equal(out["ci"][:, 3], 0)
        np.testing.assert_array_equal(out["extra"][:, 1], [0, 8])
        np.testing.assert_array_equal(out["efficient"], False)
        np.testing.assert_array_equal(out["faster"], True)

    def test_strict_goodput_and_energy_thresholds(self):
        raw, target = fixture()
        raw[0]["mJ"][2, 0, 1] += 1
        raw[1]["timedPred"][2] = raw[1]["timedPred"][0]
        raw[1]["mJ"][2] = raw[1]["mJ"][0]
        raw[1]["wallMs"][2] = raw[1]["wallMs"][0]
        out = score.summarize(raw, target)
        self.assertGreater(out["ci"][0, 3, 1], 0)
        self.assertEqual(out["ci"][1, 2, 0], 0)
        np.testing.assert_array_equal(out["efficient"], False)

    def test_malformed_measurement(self):
        raw, target = fixture()
        raw[0]["wallMs"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            score.summarize(raw, target)


if __name__ == "__main__":
    unittest.main()
