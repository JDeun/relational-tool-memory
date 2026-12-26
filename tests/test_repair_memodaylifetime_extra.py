"""Synthetic archive checks for preserved texts and independent timing schedules."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_memodaylifetime_data as data
import rtm_repair_memodaylifetime_extra as extra


class LifetimeExtraTest(unittest.TestCase):
    def test_only_public_text_and_display_order_are_carried_forward(self):
        fields = {
            "questions": np.array([f"question {p}" for p in range(64)]),
            "reports": np.arange(512).astype(str).reshape(64, 4, 2),
            "display": np.tile([0, 1, 1, 0], (64, 1)),
            "probe": np.empty((64, 3)),
        }
        with (
            patch.object(data, "PINS", {8853: "input"}),
            patch.object(data.notice, "read", return_value=fields) as read,
            patch.object(
                data.notice, "labels", side_effect=AssertionError("Leaked labels")
            ),
        ):
            meta, public = data.report()
        read.assert_called_once_with(8853)
        self.assertEqual(meta["run"], 8860)
        self.assertEqual(meta["sources"], ["input"])
        self.assertEqual(set(public), {"questions", "reports", "display"})
        for key in public:
            np.testing.assert_array_equal(public[key], fields[key], strict=True)

    def test_schedule_generators_are_independent(self):
        choice = np.arange(64) % 2
        # Substitute unrelated synthetic streams for both preregistered generators.
        generator = np.random.default_rng
        with (
            patch.object(data, "PINS", {8854: "choice"}),
            patch.object(extra.notice, "read", return_value={"choice": choice}) as read,
            patch.object(
                extra.np.random,
                "default_rng",
                side_effect=[generator(14), generator(19)],
            ) as rng,
        ):
            meta, out = extra.report()
        read.assert_called_once_with(8854)
        self.assertEqual(meta["run"], 8861)
        self.assertEqual(meta["sources"], ["choice"])
        self.assertEqual(rng.call_args_list, [call(886001), call(886002)])
        self.assertEqual(set(out), {"choice", "sequence", "order"})
        np.testing.assert_array_equal(out["choice"], choice, strict=True)
        for key, seed, rows, width in (("sequence", 14, 64, 4), ("order", 19, 8, 6)):
            expected = generator(seed)
            self.assertEqual(out[key].shape, (rows, width))
            for row in out[key]:
                np.testing.assert_array_equal(np.sort(row), np.arange(width))
                np.testing.assert_array_equal(row, expected.permutation(width))

    def test_label_forwarding_and_run_names(self):
        labels = {
            "source": np.zeros(64),
            "target": np.zeros((64, 4)),
            "truth": np.zeros((64, 4, 2)),
        }
        with patch.object(data.notice, "labels", return_value=labels):
            self.assertIs(data.labels(), labels)
        for n, label in enumerate(
            ("data", "extra", "qwen", "gemma", "policy", "score", "verify"), start=8860
        ):
            self.assertEqual(
                data.file(n, label).name,
                f"rtm-autoresearch-{n}-prefix-repair-memodaylifetime-{label}.json",
            )
        for n, label in ((8859, "verify"), (8867, "data"), (8861, "policy")):
            with self.assertRaises(ValueError):
                data.file(n, label)

    def test_reject_invalid_choice_before_scheduling(self):
        choice = np.zeros(64, dtype=np.int64)
        choice[17] = 2
        with (
            patch.object(extra.notice, "read", return_value={"choice": choice}),
            self.assertRaises(ValueError),
        ):
            extra.report()
