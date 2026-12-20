"""Check query discipline without opening the registered release profiles."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_context_trial as trial


class TestTrial(unittest.TestCase):
    def setUp(self):
        self.exp = [
            ("example", v, ["north", "south"]) for _ in range(12) for v in (0, 0, 1, 1)
        ]
        self.mask = np.zeros((3, 48), bool)
        self.mask[0, ::4] = True
        self.mask[1, 1::4] = True
        self.mask[2, 2::4] = True

    def test_strict_queries_only(self):
        def query(name, marker, *, reverse, strict):
            self.assertTrue(strict)
            self.assertTrue(marker.startswith("cedar"))
            val = "south" if reverse else "north"
            return (1, "ValueError", val, val)

        with patch.object(trial.native, "run", side_effect=query) as ask:
            response, rows = trial.purchase(self.exp, self.mask)
        self.assertEqual(ask.call_count, 36)
        self.assertEqual(len(rows), 36)
        self.assertTrue((response[~self.mask] == 2).all())

        def operations(name, marker):
            self.assertTrue(marker.startswith("mapletree"))

            def fail(x):
                def op():
                    raise ValueError(x)

                return op

            return fail("north"), fail("south")

        with patch.object(trial.native, "operations", side_effect=operations) as actual:
            y, rows = trial.targets(self.exp)
        self.assertEqual(actual.call_count, 48)
        self.assertEqual(len(rows), 48)
        self.assertFalse(set(rows[:, 2]) & {row.args[1] for row in ask.call_args_list})
        p = np.full(self.mask.shape, 0.5)
        cost, pred = trial.score(p, self.mask, response, y)
        np.testing.assert_array_equal(pred, np.where(self.mask, y, p))
        np.testing.assert_array_equal(cost, np.where(self.mask, 0.04, 0.25))
        response[0, 0] = 1 - response[0, 0]
        with self.assertRaises(ValueError):
            trial.score(p, self.mask, response, y)

    def test_refuse_overrun_and_unknown_messages(self):
        self.mask[0, 1] = True
        with patch.object(trial.native, "run") as ask:
            with self.assertRaises(ValueError):
                trial.purchase(self.exp, self.mask)
            ask.assert_not_called()
        for message in ["", "other", "cedar"]:
            with self.assertRaises(ValueError):
                trial.identify(
                    ["north", "south"], (1, "ValueError", message, message), "cedar"
                )

    def test_shared_policy_invocations(self):
        with patch.object(
            trial.native, "run", return_value=(1, "ValueError", "north", "north")
        ) as ask:
            p, events = trial.shared_lower_bound(self.exp)
        self.assertEqual(len(events), 12)
        self.assertEqual(ask.call_count, 12)
        np.testing.assert_array_equal(p, np.tile([1, 1, 0, 0], 12))
