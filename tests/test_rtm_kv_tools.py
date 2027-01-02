import json
import unittest
from collections import Counter
from itertools import product
from unittest.mock import patch

import rtm_kv_tools as tools


class ToolHistoryTests(unittest.TestCase):
    def test_factorial_and_words(self):
        words = set()
        for repeat in (0, 1):
            rows = tools.cases(repeat)
            self.assertEqual(rows, tools.cases(repeat))
            self.assertEqual(rows, json.loads(json.dumps(rows)))
            counts = Counter()
            first_tool = Counter()
            for case in rows:
                a, b = case["history"]
                rev = case["order"][0]
                self.assertEqual(case["order"], [rev, 1 - rev])
                counts[(a, b, case["error"], rev)] += 1
                first_tool[case["tools"][0]] += 1
                self.assertEqual(sorted(case["tools"]), ["RE", "SQL"])
                pairs = [*case["prior"], case["recent"], case["probe"], *case["query"]]
                self.assertEqual(len(pairs), 6)
                for pattern, subject in pairs:
                    self.assertRegex(pattern, r"^[a-z]{3}$")
                    self.assertEqual(subject, pattern.capitalize())
                    self.assertNotIn(pattern, words)
                    words.add(pattern)
            self.assertEqual(counts, Counter(product((0, 1), repeat=4)))
            self.assertEqual(first_tool, {"SQL": 8, "RE": 8})

    def test_world_and_reexecution(self):
        for repeat in (0, 1):
            with patch.object(tools, "_invoke", wraps=tools._invoke) as invoke:
                rows = tools.cases(repeat)
                self.assertEqual(invoke.call_count, 16 * 6)
            for case in rows:
                self.assertEqual(
                    case["calls"], {"observed": 3, "check": 1, "target": 2}
                )
                first, second = case["history"]
                self.assertEqual(case["recorded"], 1 - first)
                self.assertEqual(
                    int(case["recorded"] != case["checked"]), case["error"]
                )
                current = [case["checked"], second]
                expected = [current[i] for i in case["order"]]
                self.assertEqual(case["target"], expected)
                # Changing the held-out answer and the observation does not
                # change the actual environment that verification invokes.
                case["target"] = [1 - y for y in expected]
                case["checked"] ^= 1
                with patch.object(tools, "_invoke", wraps=tools._invoke) as invoke:
                    self.assertEqual(tools.verify(case, expected), [True, True])
                    self.assertEqual(invoke.call_count, 2)
                self.assertEqual(
                    tools.verify(case, [expected[0], 1 - expected[1]]), [True, False]
                )

    def test_literal_semantics(self):
        for name in ("SQL", "RE"):
            for mode in (0, 1):
                self.assertEqual(tools._invoke(name, mode, ["a.b", "a.b"]), 1)
                self.assertEqual(tools._invoke(name, mode, ["a.b", "axb"]), 0)
                self.assertEqual(tools._invoke(name, mode, ["abc", "Abc"]), mode)

    def test_invalid_inputs(self):
        for repeat in (-1, 2, True):
            with self.assertRaises(ValueError):
                tools.cases(repeat)
        with self.assertRaises(ValueError):
            tools._select_probe(0, 0, "bee")
        for guesses in ([0], [1, 2], [0, 1, 0]):
            with self.assertRaises(ValueError):
                tools.verify({}, guesses)
