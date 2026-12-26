"""Variable secondary reads share the original block energy protocol."""

import unittest

import numpy as np
import rtm_repair_memodayjoule_cost as joule
import rtm_repair_memodaystop_cost as cost
from test_repair_memodayjoule_cost import fixture as fixed


def fixture():
    raw, target, parity = fixed()
    mask = raw["timedMask"]
    mask.fill(False)
    mask[:, 3, :2] = True
    for i in range(32):
        mask[i, 0, : i % 3] = True
        # Arm 1 may assign a different pair of rows than either internal policy.
        mask[i, 1, 2 : 2 + (i + 1) % 3] = True
    reads = mask.sum(2)
    raw["secondCount"] = reads.sum(0) + reads[:4].sum(0)
    raw["forwards"] = 3 + (reads > 0).astype(np.int64)
    raw["tokenCount"] = 64 + 7 * reads
    return raw, target, parity


class StopCostTest(unittest.TestCase):
    def test_variable_reads_preserve_energy_and_timing(self):
        # The synthetic answers, clocks and NVML endpoints are unchanged.
        expected = joule.summarize(*fixed())
        args = fixture()
        for fn in (cost.summarize, cost.recount):
            row = fn(*args)
            self.assertEqual(set(row), set(expected))
            for k in expected.keys() - {"forwards", "tokenCount"}:
                np.testing.assert_allclose(row[k], expected[k])
            # 10 complete cycles, with 0/1 or 1/2 additional reads.
            np.testing.assert_array_equal(
                row["tokenCount"], 2048 + 7 * np.array([31, 33, 0, 64])
            )
            np.testing.assert_array_equal(row["forwards"], [117, 118, 96, 128])

    def test_legacy_budget_remains_the_default(self):
        args = fixture()
        for fn in (joule._inputs, joule.summarize, joule.recount):
            with self.assertRaises(ValueError):
                fn(*args)
        with self.assertRaises(ValueError):
            cost.summarize(*fixed())

    def test_subsets_and_no_rechecks(self):
        # All thresholded requests can decline a second pass.
        raw, target, parity = fixture()
        raw["timedMask"][:, :2] = False
        raw["secondCount"][:2] = 0
        raw["forwards"][:, :2] = 3
        raw["tokenCount"][:, :2] = 64
        # The fixed pair may use two different second-view lengths.
        raw["forwards"][:, 3] = 5
        raw["tokenCount"][:, 3] += 1
        out = cost.summarize(raw, target, parity)
        np.testing.assert_array_equal(out["forwards"], [96, 96, 96, 160])

    def test_changed_budget_or_input_counters(self):
        for field, index, value in (
            ("calls", (), 2302),
            ("secondCount", 0, 31),  # warmup reads omitted
            ("secondCount", 3, 71),
            ("timedMask", (2, 0, 2), True),
            ("timedMask", (2, 2, 0), True),
            ("tokenCount", (0, 0), 65),  # no second reads
            ("forwards", (0, 0), 4),
            ("forwards", (1, 0), 3),  # selected row was skipped
            ("forwards", (1, 0), 5),  # two extra calls for one row
            ("tokenCount", (1, 3), 71),  # extra row but no extra tokens
            ("forwards", (2, 3), 5),  # same pair as arm 0
            ("tokenCount", (2, 0), 77),
            ("mJ", (0, 1, 0), 0),
        ):
            with self.subTest(field=field, index=index):
                args = fixture()
                args[0][field][index] = value
                for fn in (cost.summarize, cost.recount):
                    with self.assertRaises(ValueError):
                        fn(*args)

    def test_strict_ordering_and_equal_masks_include_linear_control(self):
        raw, target, parity = fixture()
        # Same number and cost of views, but out of the internal weak ordering.
        raw["timedMask"][1, 0, [0, 2]] = [False, True]
        with self.assertRaises(ValueError):
            cost.summarize(raw, target, parity)
        raw, target, parity = fixture()
        raw["timedMask"][1, 1] = raw["timedMask"][1, 3]
        raw["tokenCount"][1, 1] += 1
        with self.assertRaises(ValueError):
            cost.summarize(raw, target, parity)
