"""Independent integer crossings and paired response-cost checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayreusecost_score as score
import rtm_repair_memodayreusecost_verify as verify


def example():
    wall = np.full((5, 64, 4), 10.0)
    wall[2, :, 0] += 4
    wall[2, :, 1:] -= 2
    target = np.zeros((64, 4), dtype=np.int64)
    pred = np.zeros((5, 64, 4), dtype=np.int64)
    pred[0, :, 0] = 1
    readings = np.tile([100, 1100], (5, 8, 1))
    readings[2, :, 1] = 850
    return {"wallMs": wall, "timedPred": pred, "mJ": readings}, target


class ReuseCostVerifyTest(unittest.TestCase):
    def setUp(self):
        self.raw, self.target = example()
        self.counts = verify.multiplicities()

    def audit(self):
        return verify.audit(self.raw, self.target, self.counts)

    def test_two_models_paired_replay_and_mutated_interval(self):
        other, _ = example()
        rng = np.random.default_rng(41)
        other["wallMs"] = rng.integers(1, 50_000_000, size=(5, 64, 4)) / 1e6
        other["mJ"][:, :, 1] += rng.integers(100, 5000, size=(5, 8))
        other["timedPred"] = rng.integers(2, size=(5, 64, 4))
        result = score.summarize([self.raw, other], self.target)
        snapshots = {
            8896: self.raw,
            8897: other,
            8899: {"target": self.target},
            8911: result,
        }
        with (
            patch.object(verify.data, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.valve, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.data, "PINS", {k: str(k) for k in snapshots}),
        ):
            meta, checked = verify.report()
            self.assertEqual(meta["run"], 8912)
            np.testing.assert_array_equal(checked["reproduced"], True)
            result["ci"][1, 3, 1] += 0.001
            with self.assertRaisesRegex(AssertionError, "ci"):
                verify.report()

    def test_permanent_crossing_exact_boundary_and_extrapolation(self):
        for a, b, n in (
            (-4, 1, -1),
            (0, 0, 1),
            (3, 0, -1),
            (-2, -3, 1),
            (1, -3, 2),
            (4, -4, 4),
            (4, -3, 5),
            (10**18 + 1, -3, 10**18 + 2),
        ):
            self.assertEqual(verify.break_even(a, b), n)

    def test_first_and_subsequent_requests_have_different_denominators(self):
        result = self.audit()
        np.testing.assert_array_equal(result["valid"], True)
        np.testing.assert_array_equal(result["delta"][:2], [4, -2])
        np.testing.assert_array_equal(result["extra"], [-128, -2])
        self.assertEqual(result["breakEven"], 3)
        self.assertTrue(result["faster"])
        self.assertTrue(result["efficient"])
        self.assertAlmostEqual(result["delta"][2], 256000 / 2432 - 192000 / 2560)
        self.assertAlmostEqual(result["delta"][3], 6 / 256 - 8 / 192)
        self.raw["wallMs"][2, :, 0] += 2
        result = self.audit()
        self.assertEqual(result["breakEven"], 4)
        self.assertFalse(result["faster"])

    def test_missing_energy_is_not_a_saving(self):
        self.raw["mJ"][2, 3] = [999, 999]
        result = self.audit()
        np.testing.assert_array_equal(result["valid"], [True, True, True, False])
        self.assertEqual(result["delta"][3], 0)
        self.assertEqual(result["extra"][1], 0)
        np.testing.assert_array_equal(result["ci"][3], 0)
        self.assertFalse(result["efficient"])
        self.assertTrue(result["faster"])

    def test_single_block_of_hits_can_disappear_under_resampling(self):
        self.raw["timedPred"][2, 8:] = 1
        result = self.audit()
        self.assertTrue(result["valid"][2])
        self.assertFalse(result["valid"][3])
        self.assertEqual(result["extra"][1], -2)
        self.assertEqual(result["delta"][3], 0)
        np.testing.assert_array_equal(result["ci"][3], 0)

    def test_invalid_request_time(self):
        for value in (0, -1, np.nan):
            self.raw["wallMs"][0, 0, 1] = value
            with self.assertRaisesRegex(ValueError, "elapsed"):
                self.audit()
