"""Small hand-written traces for the two-stage SQL environment."""

import unittest
from unittest.mock import patch

import rtm_migration_world498 as world
from rtm_order_dp498 import ALL, PAIRS

W = (1,) * 16


def script(commands, seen=None):
    remaining = iter(commands)

    def choose(*args):
        if seen is not None:
            seen.append(args)
        return next(remaining)

    return choose


class WorldTest(unittest.TestCase):
    def test_provenance(self):
        self.assertEqual(
            [world.witness(m, 11) for m in "CDIS"], ["RPc", "RPd", "R!", "RPs"]
        )

    def test_observed_paths(self):
        examples = (
            ("C", "RP", 3, ["R", "PcK"]),
            ("D", "RK", 4, ["R", "K!MK"]),
            ("D", "M", 3, ["MRK"]),
            ("I", "R", 5, ["R!BMXK"]),
            ("I", "MB", 5, ["M!", "BMXK"]),
            ("S", "MRP", 5, ["M!", "R", "PsMK"]),
            ("S", "RM", 3, ["R", "MK"]),
        )
        for mode, commands, budget, expected in examples:
            result = world.execute((mode, "C"), 19, budget, W, script(commands))
            self.assertEqual(set(result), {"moves", "db"})
            self.assertEqual([m[-1] for m in result["moves"]], expected)
            self.assertEqual(len(result["db"]), 1)
            self.assertTrue(result["db"][0]["success"])

    def test_budget_includes_failed_calls_and_probe(self):
        examples = (
            ("C", "RP", 2, ["R", "Pc"]),
            ("D", "RK", 2, ["R", "K!"]),
            ("D", "RK", 3, ["R", "K!M"]),
            ("D", "M", 2, ["MR"]),
            ("I", "R", 1, ["R!"]),
            ("I", "R", 4, ["R!BMX"]),
            ("S", "RP", 3, ["R", "PsM"]),
            ("S", "B", 2, ["BM"]),
        )
        for mode, commands, budget, expected in examples:
            with patch.object(world, "advance", wraps=world.advance) as update:
                result = world.execute((mode, "C"), 7, budget, W, script(commands))
                self.assertEqual(update.call_count, len(expected) - 1)
            self.assertEqual([m[-1] for m in result["moves"]], expected)
            self.assertEqual(len(result["db"]), 1)
            self.assertTrue(result["db"][0]["restored"])

    def test_silent_commit_hidden_from_policy(self):
        calls_c, calls_s = [], []
        c = world.execute(("C", "I"), 3, 6, W, script("RKB", calls_c))
        s = world.execute(("S", "I"), 3, 6, W, script("RKB", calls_s))
        self.assertEqual(calls_c, calls_s)
        self.assertEqual(c["moves"], s["moves"])
        self.assertEqual(
            c["moves"],
            [
                ["start", 0, 6, "R", "R"],
                ["renamed", 0, 5, "K", "K"],
                ["start", 1, 4, "B", "BMXK"],
            ],
        )
        self.assertEqual(calls_c[0], ("start", 0, 6, W, ALL))
        self.assertEqual(calls_c[-1][3], tuple(int(a in "CS") for a, b in PAIRS))
        self.assertEqual(
            calls_c[-1][4],
            ALL & ~sum(1 << i for i, (a, _) in enumerate(PAIRS) if a == "S"),
        )
        self.assertTrue(c["db"][0]["success"])
        self.assertFalse(s["db"][0]["success"])
        self.assertTrue(s["db"][0]["committed"])
        self.assertEqual(c["db"][1], s["db"][1])

    def test_second_stage_exhaustion(self):
        result = world.execute(("D", "S"), 8, 5, W, script("MRP"))
        self.assertEqual(
            result["moves"],
            [
                ["start", 0, 5, "M", "MRK"],
                ["start", 1, 2, "R", "R"],
                ["renamed", 1, 1, "P", "Ps"],
            ],
        )
        self.assertTrue(result["db"][0]["success"])
        self.assertTrue(result["db"][1]["restored"])
        self.assertEqual(
            result["db"][1]["initial"], world.Migration("S", 9).finish()["initial"]
        )

    def test_invalid_policy_and_arguments(self):
        with self.assertRaises(ValueError):
            world.execute(("C", "S"), 4, 5, W, script("P"))
        with self.assertRaises(ValueError):
            world.execute(("C", "S"), 4, 0, W, script(""))
        with self.assertRaises(ValueError):
            world.execute(("C", "S"), 4, 5, W[:-1], script(""))
