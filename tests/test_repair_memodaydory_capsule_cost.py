"""Small invented timing and storage tables for the capsule resource checks."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_capsule_cost import summarize


def _fixture():
    times = np.full((3, 8, 8), 30, np.int64)
    times[:, :, 3] = np.arange(1, 9) + np.arange(3)[:, None]
    times[:, :, 0] = 1
    before = np.full((8, 8), 10, np.int64)
    after = np.full((8, 8), 21, np.int64)
    after[:, 3] = 11
    after[:, 0] = 3
    return times, before, after


def _report(times, before, after):
    result = summarize(times, np.maximum(before, after), before, after)
    json.dumps(result, allow_nan=False)
    return result


class TestCapsuleCost(unittest.TestCase):
    def test_repeats_and_controls(self):
        result = _report(*_fixture())
        self.assertTrue(result["passed"])
        self.assertTrue(result["preForkIdentical"])
        self.assertEqual(result["preForkMismatchBatches"], [])
        write = result["arms"]["write"]
        self.assertEqual(write["totalNs"], [36, 44, 52])
        self.assertEqual(write["medianNs"], [4.5, 5.5, 6.5])
        np.testing.assert_allclose(write["p95Ns"], [7.65, 8.65, 9.65])
        self.assertEqual(
            (write["beforeBytes"], write["afterBytes"], write["peakBytes"]),
            (10, 11, 11),
        )
        self.assertEqual(result["arms"]["fullBase"]["peakBytes"], 10)
        self.assertEqual(result["writeVs"]["fullBase"]["nsSaved"], [-28, -36, -44])
        self.assertEqual(result["writeVs"]["fullBase"]["bytesSaved"], -1)
        self.assertEqual(result["writeVs"]["direct"]["bytesSaved"], 10)

    def test_strict_ties_each_repeat_and_control(self):
        for arm in (2, 7):
            for repeat in range(3):
                times, before, after = _fixture()
                times[repeat, :, arm] = times[repeat, ::-1, 3]
                result = _report(times, before, after)
                self.assertFalse(result["time"])
                self.assertTrue(result["peak"])
                self.assertFalse(result["passed"])
            times, before, after = _fixture()
            after[4, 3] = 21
            after[:, arm] = 14
            after[2, arm] = 21
            after[:, 9 - arm] = 22
            result = _report(times, before, after)
            self.assertTrue(result["time"])
            self.assertFalse(result["peak"])
            self.assertFalse(result["passed"])

    def test_same_width_masks(self):
        times, before, after = _fixture()
        after.fill(10)
        # Only the first two bits affect the peaks. For the four width
        # assignments the (base, write) peaks are (60,50), (30,50),
        # (60,60), (20,60), with 64 completions each.
        after[0, :4] = [60, 40, 20, 40]
        after[1, :4] = [30, 50, 10, 60]
        env = _report(times, before, after)["envelope"]
        self.assertEqual(env["masks"], 256)
        self.assertEqual(
            (env["writeLower"], env["ties"], env["writeHigher"]), (64, 64, 128)
        )
        self.assertEqual(env["baseMinimumBytes"], 20)
        self.assertEqual(env["writeMinimumBytes"], 50)
        self.assertEqual(env["baseMaxOfMinBytes"], 20)
        self.assertEqual(env["writeMaxOfMinBytes"], 50)
        self.assertFalse(env["baseAtPrefixFloor"])

    def test_prefix_floor_and_nonidentity(self):
        times, before, after = _fixture()
        before[5, :] = 100
        result = _report(times, before, after)
        self.assertFalse(result["passed"])
        env = result["envelope"]
        self.assertEqual(env["commonPrefixBytes"], 100)
        self.assertTrue(env["baseAtPrefixFloor"])
        self.assertEqual(env["ties"], 256)
        before[5, 0] = 99
        before[0, 7] = 12
        result = _report(times, before, after)
        self.assertFalse(result["preForkIdentical"])
        self.assertEqual(result["preForkMismatchBatches"], [0, 5])
        self.assertIsNone(result["envelope"]["commonPrefixBytes"])
        self.assertIsNone(result["envelope"]["baseAtPrefixFloor"])

    def test_large_exact_totals(self):
        times, before, after = _fixture()
        times.fill(2**62)
        times[:, 4, 3] -= 1
        result = _report(times, before, after)
        self.assertTrue(result["passed"])
        self.assertEqual(result["arms"]["write"]["totalNs"], [2**65 - 1] * 3)
        self.assertEqual(result["writeVs"]["base"]["nsSaved"], [1] * 3)

    def test_reject_invalid_inputs(self):
        times, before, after = _fixture()
        peak = np.maximum(before, after)
        for args in (
            (times, peak + 1, before, after),
            (times, peak, before, -after),
            (times[:2], peak, before, after),
            (times, peak, before[:7], after),
            (times, peak.astype(float), before, after),
            (times.astype(np.int32), peak, before, after),
            (times * 0, peak, before, after),
        ):
            with self.assertRaises(ValueError):
                summarize(*args)


if __name__ == "__main__":
    unittest.main()
