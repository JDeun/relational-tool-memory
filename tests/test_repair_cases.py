"""Audit the observation boundary of the two-field repair task."""

import datetime
import unittest
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_data as data


class RepairObservation(unittest.TestCase):
    def setUp(self):
        self.date = Mock(wraps=datetime.date.fromisoformat)
        self.number = Mock(wraps=int)
        self.pair = (
            ("date", self.date, ("2020-01-01", "2021-02-29", "bad", 1, "w", 2)),
            ("number", self.number, ("4", "five", "six", None, "seven", ())),
        )

    def test_first_failure_stops_and_only_its_repair_resumes(self):
        msg = "ValueError: day is out of range for month"
        self.assertEqual(data.observe(self.pair, 0, 1), msg)
        self.date.assert_called_once_with("2021-02-29")
        self.assertEqual(data.observe(self.pair, 0, 1, 1), msg)
        self.number.assert_not_called()
        self.assertEqual(data.observe(self.pair, 0, 1, 0), "")
        self.date.assert_called_with("2020-01-01")
        self.number.assert_called_once_with("4")

    def test_second_failure_preserves_the_first_input(self):
        msg = "ValueError: invalid literal for int() with base 10: 'five'"
        for fix in (None, 0, 1):
            self.assertEqual(
                data.observe(self.pair, 1, 1, fix), "" if fix == 1 else msg
            )
            self.date.assert_called_with("2020-01-01")
            self.number.assert_called_with("4" if fix == 1 else "five")
        for k in (2, 3, 4, 5):
            self.assertTrue(data.observe(self.pair, 1, k))
            self.number.assert_called_with(self.pair[1][2][k])

    def test_reject_bad_indices_before_running_any_call(self):
        for args in ((-1, 1), (2, 1), (0, 0), (1, 6), (1, 1, 2), (0, 2, -1)):
            with self.assertRaises(ValueError):
                data.observe(self.pair, *args)
        self.date.assert_not_called()
        self.number.assert_not_called()

    def test_sanitize_address_but_do_not_hide_unrelated_failures(self):
        self.date.side_effect = TypeError("object at 0xAC12deff; code 0x20")
        self.assertEqual(
            data.observe(self.pair, 0, 1), "TypeError: object at <address>; code 0x20"
        )
        self.date.side_effect = RuntimeError("unexpected")
        with self.assertRaises(RuntimeError):
            data.observe(self.pair, 0, 1)


class RepairCases(unittest.TestCase):
    def test_disjoint_operations_and_reproducible_permutations(self):
        pairs = data.tools()
        self.assertEqual(len(pairs), 24)
        for pair in pairs:
            self.assertEqual(len(pair), 2)
            for _, _, values in pair:
                self.assertEqual(len(set(map(repr, values))), 6)
        names = [
            {op[0] for pair in group for op in pair}
            for group in (pairs[:8], pairs[8:12], pairs[12:])
        ]
        self.assertEqual([len(s) for s in names], [16, 8, 24])
        self.assertEqual(len(set.union(*names)), 48)
        schedule = data.schedule()
        self.assertEqual(schedule.shape, (24, 4))
        self.assertIn(schedule.dtype.kind, "iu")
        np.testing.assert_array_equal(schedule, data.schedule())
        np.testing.assert_array_equal(
            np.sort(schedule, axis=1), np.tile(np.arange(4), (24, 1))
        )

    def test_report_calls_only_history_repairs_and_current_observations(self):
        original = data.observe
        past = defaultdict(dict)
        current = defaultdict(list)
        past_calls = defaultdict(Counter)

        def guarded(pair, bad, example, repair=None):
            self.assertIn(example, (1, 2, 3))
            if example != 1:
                self.assertIsNone(repair, "Current repairs are out of scope")
            receipt = original(pair, bad, example, repair)
            key = tuple(op[0] for op in pair)
            if example == 1:
                past_calls[key][bad, repair] += 1
                past[key][bad, repair] = receipt
            else:
                current[key].append(receipt)
            return receipt

        with patch.object(data, "observe", guarded):
            meta, v = data.report()
        self.assertEqual(set(meta), {"run", "registration", "split", "layout"})
        self.assertEqual(meta["split"], [8, 4, 12])
        shapes = {
            "names": (24, 2),
            "messages": (24, 6),
            "history": (24, 2, 2),
            "prompts": (24, 6, 2),
            "episode": (24, 4),
            "train": (32,),
        }
        self.assertEqual({k: x.shape for k, x in v.items()}, shapes)
        self.assertFalse(any(x.dtype.hasobject for x in v.values()))
        np.testing.assert_array_equal(v["train"], data.schedule()[:8].ravel() < 2)
        names = [[op[0] for op in pair] for pair in data.tools()]
        np.testing.assert_array_equal(v["names"], names)
        for i, row in enumerate(names):
            key = tuple(row)
            self.assertEqual(
                past_calls[key],
                Counter((j, fix) for j in (0, 1) for fix in (None, 0, 1)),
            )
            old = [past[key][j, None] for j in (0, 1)]
            self.assertTrue(all(old + current[key]))
            self.assertEqual(len(current[key]), 4)
            np.testing.assert_array_equal(v["messages"][i], old + current[key])
            np.testing.assert_array_equal(v["history"][i], [["", old[0]], [old[1], ""]])
            for j, msg in enumerate(old + current[key]):
                for k, (a, b) in enumerate((row, row[::-1])):
                    self.assertEqual(
                        v["prompts"][i, j, k],
                        f"Which Python call raised this error?\n{msg}\nA. {a}\nB. {b}\nAnswer:",
                    )
            for j, msg in enumerate(current[key]):
                left, right = (
                    SequenceMatcher(None, msg, previous, autojunk=False).ratio()
                    for previous in old
                )
                self.assertAlmostEqual(v["episode"][i, j], left - right)

    def test_unlabelled_schedule_cannot_change_report_for_equal_messages(self):
        # With indistinguishable current errors a hidden permutation cannot
        # legitimately alter any exported feature, target or prompt.
        def synthetic(pair, bad, example, repair=None):
            if example == 1:
                return "" if repair == bad else f"Prior {bad}"
            return "Same diagnostic"

        schedule = data.schedule()
        reordered = schedule.copy()
        reordered[8:] ^= 2
        with patch.object(data, "observe", synthetic):
            meta, baseline = data.report()
            with patch.object(data, "schedule", return_value=reordered):
                other_meta, other = data.report()
        self.assertEqual(meta, other_meta)
        self.assertEqual(set(baseline), set(other))
        for key in baseline:
            np.testing.assert_array_equal(baseline[key], other[key])
