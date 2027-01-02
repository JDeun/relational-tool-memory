"""Checks on handwritten rows and non-study seeds only."""

import unittest
from collections import Counter, defaultdict
from itertools import product

from rtm_parser_cases497 import _build, cases, count


class ParserCases(unittest.TestCase):
    def test_real_option_effects(self):
        for tool in ("csv", "shlex"):
            for state in range(4):
                q, e = bool(state & 1), bool(state & 2)
                self.assertEqual(count(tool, state, '"x,y",z'), 3 - q)
                self.assertEqual(count(tool, state, r"x\,y,z"), 3 - e)
                self.assertEqual(count(tool, state, r'"x,y",z\,w'), 4 - q - e)
                self.assertEqual(
                    count(tool, state, 'v"x,y",z'), 3 - (tool == "shlex" and q)
                )

    def test_reject_unknown(self):
        for tool, state in (("other", 0), ("csv", -1), ("shlex", 4)):
            with self.assertRaises(ValueError):
                count(tool, state, "x,y")
        for split in (-1, 3):
            with self.assertRaises(ValueError):
                list(cases(split))

    def test_crossed_presentation_and_disjoint_lines(self):
        ids, seen = set(), set()
        targets = defaultdict(Counter)
        for split in range(3):
            rows = list(_build(split, 702 + split))
            self.assertEqual(rows, list(_build(split, 702 + split)))
            self.assertEqual(len(rows), 48)
            groups = defaultdict(list)
            for row in rows:
                self.assertNotIn(row["id"], ids)
                ids.add(row["id"])
                groups[row["line"]].append(row)
                question, literal, choices, _ = row["prompt"].splitlines()
                self.assertEqual(literal, row["line"])
                self.assertIn(row["tool"], question)
                self.assertIn(str(row["target"]), question)
                answers = ("Yes", "No") if row["lang"] == "en" else ("예", "아니요")
                first = int(row["reverse"])
                self.assertEqual(
                    choices, f"A. {answers[first]}  B. {answers[1 - first]}"
                )
            self.assertTrue(seen.isdisjoint(groups))
            seen.update(groups)
            variants = (
                set(product(("csv", "shlex"), ("en", "ko"), (False, True)))
                if split
                else {("csv", "en", False), ("csv", "en", True)}
            )
            for line, group in groups.items():
                self.assertEqual(line.count('"'), 2)
                self.assertEqual(line.count("\\"), 1)
                self.assertEqual(len(group), len(variants))
                self.assertEqual(
                    {(r["tool"], r["lang"], r["reverse"]) for r in group}, variants
                )
                ((family, target),) = {(r["family"], r["target"]) for r in group}
                targets[bool(split), family][target] += 1
        self.assertEqual(len(targets), 12)
        for (held, _), tally in targets.items():
            self.assertEqual(tally, {4: 1, 5: 1} if held else {4: 2, 5: 2})

    def test_behavior_on_fresh_fixtures(self):
        for split in range(3):
            for row in _build(split, 871 + split):
                for state in range(4):
                    quote = bool(state & 1)
                    escape = bool(state & 2)
                    expected = {
                        "quote": quote,
                        "escape": escape,
                        "inline": quote and row["tool"] == "shlex",
                        "both": quote and escape,
                        "plain_yes": True,
                        "plain_no": False,
                    }
                    actual = count(row["tool"], state, row["line"]) == row["target"]
                    self.assertEqual(actual, expected[row["family"]])
