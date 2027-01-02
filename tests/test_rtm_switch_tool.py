import json
import unittest
from decimal import Decimal, localcontext
from unittest.mock import patch

import rtm_switch_tool as tool


class SwitchEvidence(unittest.TestCase):
    def test_reproducible(self):
        first = tool.build()
        self.assertEqual(first, tool.build())
        self.assertEqual(first, json.loads(json.dumps(first)))
        self.assertEqual(
            {k: len(v) for k, v in first.items()}, {"train": 6, "A": 4, "B": 4}
        )
        with localcontext() as context:
            context.prec = 1
            self.assertEqual(tool.build(), first)

    def test_input_partitions(self):
        leading = {"train": "1234", "A": "56", "B": "78"}
        seen = set()
        for tag, groups in tool.build().items():
            for number, group in enumerate(groups):
                self.assertEqual(
                    set(group), {"inputs", "observed", "answers", "choices", "edits"}
                )
                self.assertEqual(len(group["inputs"]), 4)
                for i, text in enumerate(group["inputs"]):
                    magnitude = text.removeprefix("-")
                    self.assertEqual(
                        text.startswith("-"), bool(number % 2) if i < 2 else i == 3
                    )
                    self.assertIn(magnitude[0], leading[tag])
                    middle = ("0", "9", "[1-8]", "[1-8]")[i]
                    self.assertRegex(magnitude, rf"^[1-8]\.[1-8]{middle}[1-8]$")
                    self.assertNotIn(magnitude, seen)
                    seen.add(magnitude)
        self.assertEqual(len(seen), 56)

    def test_canonical_classes(self):
        for groups in tool.build().values():
            for i, group in enumerate(groups):
                obs = group["observed"]
                self.assertEqual(len(obs), 4)
                for column in range(2):
                    self.assertEqual(len({p[column] for p in obs}), 3)
                    shared = (i + column) % 2
                    self.assertEqual(obs[shared][column], obs[shared + 2][column])
                self.assertEqual(len({tuple(pair) for pair in obs}), 4)
                for row in obs + group["answers"]:
                    for value in row:
                        self.assertFalse(value.endswith(("0", ".")))

    def test_actual_rounding_and_order(self):
        group = tool._group(["1.101", "2.191", "3.456", "-4.121"])
        self.assertEqual(
            group["answers"],
            [["3.4", "-4.2"], ["3.5", "-4.1"], ["3.45", "-4.13"], ["3.46", "-4.12"]],
        )
        self.assertEqual(
            group["choices"],
            [["3.4", "3.45", "3.46", "3.5"], ["-4.1", "-4.12", "-4.13", "-4.2"]],
        )

    def test_edit_calls_and_labels(self):
        with patch.object(tool, "Context", wraps=tool.Context) as context:
            data = tool.build()
            self.assertEqual(context.call_count, 14 * 4 * 4)
        for groups in data.values():
            for group in groups:
                for i, (precision, direction) in enumerate(group["edits"]):
                    self.assertEqual(precision, group["answers"][i ^ 2])
                    self.assertEqual(direction, group["answers"][i ^ 1])
                for column, choices in enumerate(group["choices"]):
                    self.assertEqual(len(set(choices)), 4)
                    self.assertEqual(
                        sorted(choices, key=lambda x: abs(Decimal(x))), choices
                    )
                    self.assertCountEqual(
                        choices, [row[column] for row in group["answers"]]
                    )

    def test_invalid_partitions(self):
        with self.assertRaises(ValueError):
            tool._group(["1.111", "1.191", "2.555", "-3.144"])
        with self.assertRaises(ValueError):
            tool._group(["1.101", "1.191", "2.505", "-3.144"])
