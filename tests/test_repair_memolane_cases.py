"""Verify the R8023 public observations and both direct decisions locally."""

import unittest
from itertools import product
from unittest.mock import call, patch

import numpy as np
import rtm_repair_memolane_env as env
from rtm_repair_memolane_cases import build, decide


class LaneCases(unittest.TestCase):
    def test_layout_and_observations(self):
        x = build()
        kinds = {
            "U": ("transport", "site", "preferred", "other"),
            "i": ("cap", "request"),
            "b": ("old", "now", "historical", "fresh"),
        }
        self.assertEqual(set(x), set().union(*kinds.values()))
        for kind, names in kinds.items():
            for name in names:
                self.assertEqual(x[name].shape, (32,))
                self.assertEqual(x[name].dtype.kind, kind)
        cases = product(
            ("openapi", "mcp"),
            ("north", "south"),
            ("amber", "slate"),
            (False, True),
            (False, True),
        )
        for i, row in enumerate(cases):
            keys = ("transport", "site", "preferred", "old", "now")
            self.assertEqual(tuple(x[k][i] for k in keys), row)
            transport, site, preferred, old, now = row
            self.assertEqual({preferred, x["other"][i]}, {"amber", "slate"})
            self.assertEqual(x["cap"][i], {"north": 3, "south": 7}[site])
            self.assertEqual(x["request"][i], x["cap"][i] + 2)
            initially_limited = (
                preferred == {"openapi": "amber", "mcp": "slate"}[transport]
            )
            self.assertEqual(x["historical"][i], initially_limited == old)
            self.assertEqual(x["fresh"][i], initially_limited != now)
        # For each fixed transport, site and preference, exactly two histories
        # remain reliable and two are contradicted by the opposite-lane check.
        stable = x["old"] == x["now"]
        np.testing.assert_array_equal(stable, x["historical"] != x["fresh"])
        for flag in (stable, x["historical"], x["fresh"]):
            np.testing.assert_array_equal(flag.reshape(8, 4).sum(1), 2)

    def test_exactly_two_public_calls(self):
        with patch.object(env, "preview", side_effect=[False, True] * 32) as preview:
            x = build()
        expected = []
        for i in range(32):
            t, site = x["transport"][i].item(), x["site"][i].item()
            amount = x["request"][i].item()
            expected.append(
                call(t, site, x["old"][i].item(), x["preferred"][i].item(), amount)
            )
            expected.append(
                call(t, site, x["now"][i].item(), x["other"][i].item(), amount)
            )
        self.assertEqual(preview.call_args_list, expected)
        self.assertFalse(x["historical"].any())
        self.assertTrue(x["fresh"].all())

    def test_execution_and_optimality(self):
        x = build()
        for i in range(32):
            transport, site, now = (
                x[k][i].item() for k in ("transport", "site", "now")
            )
            args = [x[k][i] for k in ("preferred", "other", "cap", "request", "fresh")]
            preferred, other, _, request, _ = args
            start = env.prefix(transport, site)
            for task in (0, 1):
                with patch.object(env, "preview", side_effect=AssertionError):
                    lane, amount = decide(*args, task)
                result = env.execute(
                    transport, site, now, start, env.suffix(transport, lane, amount)
                )
                self.assertEqual(result, (True, True, lane, amount))
                if task == 0:
                    self.assertEqual(amount, request)
                    self.assertIn(lane, (preferred, other))
                    if lane != preferred:
                        self.assertFalse(
                            env.preview(transport, site, now, str(preferred), amount)
                        )
                else:
                    self.assertEqual(lane, preferred)
                    self.assertLessEqual(amount, request)
                    for larger in range(amount + 1, int(request) + 1):
                        self.assertFalse(
                            env.preview(transport, site, now, lane, larger)
                        )

    def test_low_request_and_unknown_task(self):
        for task in (0, 1):
            self.assertEqual(decide("slate", "amber", 7, 5, True, task), ("slate", 5))
        with self.assertRaises(ValueError):
            decide("amber", "slate", 3, 5, False, 2)
