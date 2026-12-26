"""Synthetic resource accounting for one-view students and the paired teacher."""

import unittest

import numpy as np
import rtm_repair_memodayjoule_cost as joule
import rtm_repair_memodayteach_cost as cost
from test_repair_memodayjoule_cost import fixture as prior


def fixture():
    raw, target, parity = prior()
    raw["timedMask"][:, :3] = False
    raw["secondCount"][:3] = 0
    for key in ("forwards", "tokenCount"):
        raw[key][:, :2] = raw[key][:, 2:3]
    return raw, target, parity


class TeachCostTest(unittest.TestCase):
    def test_same_clock_and_energy_accounting(self):
        expected = joule.summarize(*prior())
        expected["forwards"] = [32, 32, 32, 64]
        expected["tokenCount"] = 528 * np.array([8, 8, 8, 16])
        for fn in (cost.summarize, cost.recount):
            row = fn(*fixture())
            self.assertEqual(set(row), set(expected))
            for key in expected:
                np.testing.assert_allclose(row[key], expected[key], err_msg=key)

    def test_grouped_teacher_can_reuse_batches_or_add_eight(self):
        args = fixture()
        raw = args[0]
        # Each view has four sequences of length 2 and four of length 3.
        raw["forwards"][0] = [2, 2, 2, 2]
        raw["tokenCount"][0] = [20, 20, 20, 40]
        # Eight new lengths (3 through 10) beside eight of length 2.
        raw["forwards"][1, 3] = 9
        raw["tokenCount"][1, 3] = 16 + sum(range(3, 11))
        row = cost.summarize(*args)
        np.testing.assert_array_equal(row["forwards"], [33, 33, 33, 71])
        np.testing.assert_array_equal(row["tokenCount"], [4236] * 3 + [8508])

    def test_per_batch_equality_even_when_totals_match(self):
        for key in ("forwards", "tokenCount"):
            for arm in range(3):
                args = fixture()
                raw = args[0]
                raw["forwards"][8:10] = [2, 2, 2, 4]
                raw[key][8, arm] += 1
                raw[key][9, arm] -= 1
                for fn in (cost.summarize, cost.recount):
                    with (
                        self.subTest(key=key, arm=arm, fn=fn),
                        self.assertRaises(ValueError),
                    ):
                        fn(*args)

    def test_invalid_inputs(self):
        for field, index, value in (
            ("calls", (), 2048),
            ("secondCount", 1, 1),
            ("secondCount", 3, 256),
            ("timedMask", (4, 2, 6), True),
            ("timedMask", (3, 3, 0), False),
            ("forwards", (3, slice(3)), 0),
            ("forwards", (3, slice(3)), 9),
            ("forwards", (3, slice(3)), 3),
            ("forwards", (4, 3), 1),
            ("forwards", (1, 3), 10),
            ("tokenCount", (0, slice(3)), 7),
            ("tokenCount", (2, 3), 31),
            ("spanNs", (0, 1), 0),
        ):
            with self.subTest(field=field, index=index, value=value):
                args = fixture()
                args[0][field][index] = value
                for fn in (cost.summarize, cost.recount):
                    with self.assertRaises(ValueError):
                        fn(*args)
