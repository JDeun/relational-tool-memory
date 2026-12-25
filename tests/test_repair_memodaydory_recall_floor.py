"""Exercise strict resource frontiers without live trial inputs."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_recall_floor as floor


class Floor(unittest.TestCase):
    def setUp(self):
        self.t = np.full((3, 10, 8), 100, dtype=np.int64)
        self.p = np.full_like(self.t, 90)
        self.b = np.full_like(self.t, 50)
        self.order = np.tile(np.arange(10, dtype=np.int64), (3, 8, 1))
        self.t[:, 2] = 99
        self.p[:, 2] = 89

    def run_trial(self):
        result = floor.diagnose(self.t, self.p, self.b, self.order)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        return result

    def test_no_need_for_edits_and_ties(self):
        r = self.run_trial()
        self.assertEqual(
            r["subsets"]["joint"],
            {"count": 256, "minSize": 0, "minimum": [[]], "mandatory": []},
        )
        self.assertTrue(all(r["measuredPass"].values()))
        self.t[:, 2] = 100
        self.p[:, 2] = 90
        r = self.run_trial()
        self.assertFalse(any(r["measuredPass"].values()))
        self.assertEqual(r["subsets"]["time"]["count"], 255)
        self.assertEqual(r["subsets"]["time"]["mandatory"], [])
        self.assertEqual(r["subsets"]["joint"]["minimum"], [list(range(8))])
        self.assertEqual(r["repeats"][0]["minimumPeakSavingBytes"], [1] * 8)
        self.assertEqual(r["repeats"][0]["minimumTimeSavingNs"], 1)

    def test_joint_across_runs(self):
        # Peak binds at 0 in the first run. Increment binds at 1 in
        # the second. Another peak in the last run would require three.
        self.b[0, 2, 0] = 60
        self.p[0, 2, 0] = 91
        self.b[1, 2, 1] = 40
        self.p[1, 2, 1] = 83
        r = self.run_trial()
        self.assertTrue(r["possibleChangingAtMostTwo"])
        self.assertEqual(r["subsets"]["joint"]["mandatory"], [0, 1])
        self.assertEqual(r["subsets"]["joint"]["minimum"], [[0, 1]])
        self.assertEqual(r["subsets"]["joint"]["count"], 64)
        self.assertEqual(r["repeats"][0]["minimumPeakSavingBytes"][0], 2)
        self.assertEqual(r["repeats"][1]["minimumPeakSavingBytes"][1], 4)
        self.p[2, 2, 3] = 90
        r = self.run_trial()
        self.assertFalse(r["possibleChangingAtMostTwo"])
        self.assertEqual(r["subsets"]["joint"]["minimum"], [[0, 1, 3]])
        self.assertEqual(r["subsets"]["joint"]["count"], 32)

    def test_independent_limits(self):
        self.t[0, 0] = 98
        self.p[0, 3] = 85
        self.b[0, 3] = 40
        self.b[0, 8] = 60
        r = self.run_trial()
        v = r["repeats"][0]
        self.assertEqual(v["maximumPeakBytes"], [79] * 8)
        self.assertEqual(v["minimumPeakSavingBytes"], [10] * 8)
        self.assertEqual(v["minimumTimeSavingNs"], 9)
        self.assertEqual(
            [v["comparison"][k]["binding"] for k in floor.METRICS], [[0], [3], [8]]
        )
        self.assertEqual(
            v["comparison"]["peak"]["paired"]["3"]["winTieLoss"], [0, 0, 8]
        )
        self.assertEqual(
            v["comparison"]["extra"]["paired"]["3"]["winTieLoss"], [8, 0, 0]
        )

    def test_infeasible_starts(self):
        self.p[0, 2, 4] = self.b[0, 2, 4] = 90
        r = self.run_trial()
        self.assertEqual(r["repeats"][0]["immutableStartBlocks"], [4])
        self.assertIsNone(r["subsets"]["joint"]["minSize"])
        self.assertEqual(r["subsets"]["extra"]["minSize"], 0)
        self.p[0, 3] = self.b[0, 3] = 93
        r = self.run_trial()
        self.assertIsNone(r["subsets"]["extra"]["mandatory"])
        self.assertEqual(r["repeats"][0]["immutableStartBlocks"], list(range(8)))

    def test_extremes_and_lower_time_limit(self):
        self.t[:, 2] = np.iinfo(np.int64).max
        r = self.run_trial()
        self.assertEqual(r["subsets"]["time"]["minSize"], 8)
        self.assertGreater(r["repeats"][0]["minimumTimeSavingNs"], 2**64)
        self.t[0, 4] = 1
        r = self.run_trial()
        self.assertIsNone(r["subsets"]["time"]["minSize"])
        self.assertFalse(r["possibleChangingAtMostTwo"])

    def test_reject_invalid_and_tampered(self):
        with (
            patch.object(
                floor, "enumerate_plans", return_value=np.zeros((256, 3, 3), bool)
            ),
            self.assertRaises(ArithmeticError),
        ):
            self.run_trial()
        self.p[0, 1, 1] = 10
        with self.assertRaises(ValueError):
            self.run_trial()
        self.p[0, 1, 1] = 90
        self.order[0, 1, 3] = 0
        with self.assertRaises(ValueError):
            self.run_trial()

    def test_multiple_shapes_of_failure(self):
        rng = np.random.default_rng(981001)
        for _ in range(15):
            self.t[:] = rng.integers(1, 1000, size=self.t.shape)
            self.b[:] = rng.integers(1, 200, size=self.t.shape)
            self.p[:] = self.b + rng.integers(0, 1000, size=self.t.shape)
            self.order[:] = rng.permuted(self.order, axis=-1)
            result = self.run_trial()
            for r, row in enumerate(result["repeats"]):
                for j in floor.DIRECT:
                    drift = result["orderSensitivity"]["repeats"][r][str(j)]
                    delta = row["comparison"]["time"]["paired"][str(j)]["delta"]
                    self.assertEqual(drift["differenceNs"], sum(delta))
