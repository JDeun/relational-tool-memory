"""Synthetic paired-view budgets, block energy and median batch latency."""

import unittest

import numpy as np
import rtm_repair_memodayboth_cost as cost
import rtm_repair_memodayjoule_cost as joule
from test_repair_memodayjoule_cost import fixture as previous


def fixture():
    raw, target, parity = previous()
    del raw["secondCount"], raw["timedMask"]
    raw["forwards"] = np.tile([4, 4, 4, 3], (32, 1))
    raw["tokenCount"] = np.arange(1, 33)[:, None] * np.array([80, 80, 80, 32])
    return raw, target, parity


class BothCostTest(unittest.TestCase):
    def test_energy_and_median(self):
        expected = joule.summarize(*previous())
        expected["forwards"] = [128, 128, 128, 96]
        expected["tokenCount"] = 528 * np.array([80, 80, 80, 32])
        expected["medianMs"] = np.array([21, 20, 42, 10]) * 16.5
        expected["valid"][0] = False
        raw, target, parity = fixture()
        parity[0] = False
        for fn in (cost.summarize, cost.recount):
            result = fn(raw, target, parity)
            self.assertEqual(set(result), set(expected))
            for field, value in expected.items():
                np.testing.assert_allclose(result[field], value, err_msg=field)

    def test_grouping_boundaries_and_skew(self):
        raw, target, parity = fixture()
        raw["forwards"][:3] = [[2, 2, 2, 1], [8, 8, 8, 8], [16, 16, 16, 8]]
        raw["tokenCount"][0] = [16, 16, 16, 8]
        raw["time"][0, :, 0] *= 0.01
        for fn in (cost.summarize, cost.recount):
            result = fn(raw, target, parity)
            np.testing.assert_array_equal(result["forwards"], [142, 142, 142, 104])
            np.testing.assert_array_equal(
                result["medianMs"], np.array([21, 20, 42, 10]) * 16.5
            )

    def test_bad_workloads(self):
        for key, idx, value in (
            ("calls", (), 2048),
            ("forwards", (0, 3), 0),
            ("forwards", (0, 3), 9),
            ("forwards", (0, 3), 5),
            ("forwards", (0, slice(None)), [1, 1, 1, 1]),
            ("forwards", (0, slice(None)), [12, 12, 12, 3]),
            ("forwards", (1, 0), 5),
            ("forwards", (1, 2), 3),
            ("tokenCount", (0, 3), 7),
            ("tokenCount", (0, 3), 73),
            ("tokenCount", (0, 1), 79),
            ("tokenCount", (2, 2), 239),
            ("timedOrder", (0, 0), 32),
            ("spanNs", (0, 0), 1),
        ):
            args = fixture()
            args[0][key][idx] = value
            for fn in (cost.summarize, cost.recount):
                with (
                    self.subTest(key=key, idx=idx, value=value, fn=fn),
                    self.assertRaises(ValueError),
                ):
                    fn(*args)

    def test_per_batch_matching_and_counter_types(self):
        for key in ("forwards", "tokenCount"):
            for kind in ("short", "int32", "same total"):
                args = fixture()
                x = args[0][key]
                if kind == "short":
                    args[0][key] = x[:-1]
                elif kind == "int32":
                    args[0][key] = x.astype(np.int32)
                else:
                    x[:2, 2] += [1, -1]
                for fn in (cost.summarize, cost.recount):
                    with (
                        self.subTest(key=key, kind=kind, fn=fn),
                        self.assertRaises(ValueError),
                    ):
                        fn(*args)


if __name__ == "__main__":
    unittest.main()
