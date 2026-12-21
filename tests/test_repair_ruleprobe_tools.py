"""R7339. Verify the table generators and their operations without model outputs."""

import unittest
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import rtm_repair_ruleprobe_tools as tools
from test_repair_followon_inputs import fields, key


def _table(text):
    return np.array([row.split() for row in text.split("|")], dtype=int)


def _layout(text):
    table = _table(text)
    return tuple(np.all(np.diff(table, axis=ax) > 0) for ax in (1, 0))


def _rules(table):
    r, c = table, table.T
    return (
        (r[:, 0], r[:, 2]),
        (c.min(1), np.median(c, axis=1)),
        (np.median(r, axis=1), r.max(1)),
        (np.ptp(c, axis=1), np.rint(c.mean(1))),
        (np.abs(r[:, 0] - r[:, 2]), r[:, 1]),
        (r.sum(1), c.sum(1)),
        (r[:, :2].min(1), r[:, 1:].max(1)),
        (np.abs(np.diff(c, axis=1)).sum(1), np.maximum.accumulate(c, axis=1).sum(1)),
    )


class RuleProbeTools(unittest.TestCase):
    def test_bank_and_literals(self):
        bank = tools.bank()
        self.assertEqual(bank.shape, (8, 20))
        self.assertEqual(bank.dtype.kind, "U")
        self.assertEqual(np.shape(tools.NAMES), (8, 2))
        self.assertEqual(len(set(np.ravel(tools.NAMES))), 16)
        self.assertEqual(
            sha256("\n".join(bank.flat).encode()).hexdigest(),
            "cd3b43597d6797be3db48fef017b77057f5092288c48de0848ce2688c559d811",
        )
        self.assertFalse(np.shares_memory(bank, tools.bank()))
        self.assertEqual(len(set(map(key, fields(bank, tools.execute)))), 480)
        for row in bank:
            for i, text in enumerate(row):
                self.assertEqual(_layout(text), (i < 4, i < 4))

    def test_probe_layouts_and_independence(self):
        with patch.object(
            tools, "execute", side_effect=AssertionError("No calls allowed")
        ):
            probes = tools.probes()
        self.assertEqual(probes.shape, (16, 4))
        self.assertEqual(probes.dtype.kind, "U")
        self.assertEqual(
            sha256("\n".join(probes.flat).encode()).hexdigest(),
            "d58afe6dbdda1e8d9a1810200ea309a0b7492afe918a6e6e293458d6960b8d17",
        )
        self.assertFalse(np.shares_memory(probes, tools.probes()))
        self.assertEqual(len(set(probes.flat) | set(tools.bank().flat)), 224)
        for both, rows, columns, _ in probes:
            self.assertEqual(_layout(both), (True, True))
            self.assertEqual(_layout(rows), (True, False))
            self.assertEqual(_layout(columns), (False, True))

    def test_independent_operations(self):
        bank, probes = tools.bank(), tools.probes()
        for g, order in enumerate(
            ("012", "210", "201", "120", "102", "021", "120", "201")
        ):
            for text in (*bank[g], *probes[2 * g : 2 * g + 2].flat):
                with self.subTest(group=g, text=text):
                    x = _table(text)
                    self.assertEqual(x.shape, (3, 3))
                    self.assertEqual(np.unique(x).size, 9)
                    self.assertTrue(10 <= x.min() <= x.max() <= 99)
                    for side, values in enumerate(_rules(x)[g]):
                        expected = " ".join(f"{int(values[int(i)]):03d}" for i in order)
                        self.assertEqual(tools.execute(g, side, text), expected)

    def test_outside_grammar(self):
        # Increasing demonstrations cannot distinguish the last four rules
        # from these reductions, even with their exact output order.
        bank = tools.bank()
        for g in (6, 7):
            for text in bank[g, :4]:
                table = _table(text)
                if g == 6:
                    alternatives = table.min(1), table.max(1)
                else:
                    alternatives = np.ptp(table, axis=0), table.sum(0)
                for actual, expected in zip(
                    _rules(table)[g], alternatives, strict=True
                ):
                    np.testing.assert_array_equal(actual, expected)

        # A single nonmonotone input rules out every row or column reduction
        # in the grammar under all output permutations.
        text = "89 43 12|25 90 58|67 19 74"
        table = _table(text)
        possible = set()
        for t in (table, table.T):
            for result in (
                t.min(1),
                t.max(1),
                *t.T,
                np.median(t, axis=1),
                t.sum(1),
                np.ptp(t, axis=1),
                abs(t[:, 0] - t[:, 2]),
                np.rint(t.mean(1)),
            ):
                possible.add(tuple(sorted(result)))
        for g in (6, 7):
            for side in (0, 1):
                answer = tools.execute(g, side, text)
                self.assertNotIn(tuple(sorted(map(int, answer.split()))), possible)

    def test_invalid(self):
        x = "11 22 33|44 55 66|77 88 99"
        for g, side, text in (
            (-1, 0, x),
            (8, 1, x),
            (0, 2, x),
            (0, 0, ""),
            (1, 0, x[:-1]),
            (2, 1, x.replace("55", "22")),
            (3, 0, x.replace("44", "04")),
            (7, 0, x.replace("|", " ")),
            (0, 0, x + " "),
            (1, 0, x.replace("33", "100")),
        ):
            with self.subTest(group=g, text=text), self.assertRaises(ValueError):
                tools.execute(g, side, text)
