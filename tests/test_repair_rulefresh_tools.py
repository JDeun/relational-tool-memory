"""R7354. Check held-out table construction without probe feedback or model votes."""

import unittest
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import rtm_repair_rulefresh_tools as tools
import rtm_repair_ruleprobe_tools as prior
from rtm_repair_ruleprobe_programs import pack, predict
from test_repair_followon_inputs import fields, key


def _grid(text):
    return np.array([row.split() for row in text.split("|")], dtype=int)


def _layout(text):
    table = _grid(text)
    return tuple(np.all(np.diff(table, axis=ax) > 0) for ax in (1, 0))


def _reference(r):
    c = r.T
    mid = np.median(r, axis=1)
    # Largest improvement between an earlier and a later measurement.
    rise = (r - np.minimum.accumulate(r, axis=1)).max(1)
    trimmed = np.rint((c[:, 0] + np.median(c, axis=1) + c[:, 2]) / 3)
    # Write the two nested extrema in their equivalent distributive forms.
    upper = np.minimum(r[:, :2], r[:, 2:]).max(1)
    lower = np.maximum(c[:, 1:], c[:, :1]).min(1)
    return (
        (r.min(1)[[1, 2, 0]], c[:, 2][[2, 0, 1]]),
        (c[:, 1][[1, 0, 2]], np.rint(r.mean(1))[[0, 2, 1]]),
        (mid, mid[::-1]),
        (c.sum(1)[[1, 0, 2]], np.ptp(r, axis=1)[[2, 0, 1]]),
        (abs(c[:, 0] - c[:, 2])[[0, 2, 1]], r[:, 2][::-1]),
        (c.max(1)[[2, 0, 1]], c[:, 0][[1, 2, 0]]),
        (upper[::-1], lower),
        (rise[[1, 0, 2]], trimmed[[1, 2, 0]]),
    )


class RuleFreshTools(unittest.TestCase):
    def test_independent_literals_and_names(self):
        bank = tools.bank()
        self.assertEqual(bank.shape, (8, 20))
        self.assertEqual(bank.dtype.kind, "U")
        self.assertFalse(np.shares_memory(bank, tools.bank()))
        self.assertEqual(np.shape(tools.NAMES), (8, 2))
        self.assertEqual(
            len(set(np.ravel(tools.NAMES)) | set(np.ravel(prior.NAMES))), 32
        )
        current = set(map(key, fields(bank, tools.execute)))
        earlier = set(map(key, fields(prior.bank(), prior.execute)))
        earlier.update(map(key, fields(prior.probes().reshape(8, 8), prior.execute)))
        self.assertEqual(len(current), 480)
        self.assertFalse(current & earlier)
        self.assertEqual(
            sha256("\n".join(bank.flat).encode()).hexdigest(),
            "429f74ac5d2dcfb7d34ec4d00f225b9e047735d34f5ef84555ac91d09a75e920",
        )
        for row in bank:
            for i, text in enumerate(row):
                self.assertEqual(_layout(text), (i < 4, i < 4))

    def test_probe_inputs_independent_of_replies(self):
        with (
            patch.object(
                tools, "execute", side_effect=AssertionError("Unexpected call")
            ),
            patch.object(
                prior, "execute", side_effect=AssertionError("Unexpected old call")
            ),
        ):
            probes = tools.probes()
        self.assertEqual(probes.shape, (16, 4))
        self.assertEqual(probes.dtype.kind, "U")
        self.assertEqual(
            sha256("\n".join(probes.flat).encode()).hexdigest(),
            "206406bb38fdee5a5e0390ab56336f22e86af8a83b6afec27d7651584ac80ba4",
        )
        combined = np.concatenate(
            [a.ravel() for a in (tools.bank(), probes, prior.bank(), prior.probes())]
        )
        self.assertEqual(len(set(map(key, combined))), 448)
        for both, rows, cols, _ in probes:
            self.assertEqual(_layout(both), (True, True))
            self.assertEqual(_layout(rows), (True, False))
            self.assertEqual(_layout(cols), (False, True))

    def test_assignments_and_operations(self):
        bank = tools.bank()
        probes = tools.probes()
        swapped = {0, 4, 6, 7}
        with patch.object(tools, "_SWAPPED", frozenset()):
            np.testing.assert_array_equal(bank, tools.bank())
            np.testing.assert_array_equal(probes, tools.probes())
        for g, row in enumerate(bank):
            for text in (*row, *probes[2 * g : 2 * g + 2].flat):
                with self.subTest(group=g, text=text):
                    grid = _grid(text)
                    self.assertEqual(grid.shape, (3, 3))
                    self.assertEqual(np.unique(grid).size, 9)
                    self.assertTrue(10 <= grid.min() <= grid.max() <= 99)
                    for rule, values in enumerate(_reference(grid)[g]):
                        expected = " ".join(f"{int(v):03d}" for v in values)
                        self.assertEqual(
                            tools.execute(g, rule ^ (g in swapped), text), expected
                        )

    def test_monotone_explanations_and_outside_grammar(self):
        bank = tools.bank()
        witness = "19 90 60|70 33 92|78 76 37"
        for g in (6, 7):
            for side in (0, 1):
                # Require a single grammar member explaining every demonstration.
                shared = np.ones(120, dtype=bool)
                for x in bank[g, :4]:
                    shared &= predict(x) == pack(tools.execute(g, side, x))
                self.assertTrue(shared.any())
                # No reduction, axis or permutation can explain this new table.
                value = pack(tools.execute(g, side, witness))
                self.assertFalse((predict(witness) == value).any())

    def test_invalid_inputs(self):
        text = "11 22 33|44 55 66|77 88 99"
        for g, side, x in (
            (-1, 0, text),
            (8, 0, text),
            (0, 2, text),
            (0, 0, ""),
            (1, 0, text.replace("99", "00")),
            (2, 1, text.replace("44", "55")),
            (3, 0, text[1:]),
            (4, 1, text.replace("|", ",")),
            (5, 0, text + " "),
        ):
            with self.subTest(group=g, text=x), self.assertRaises(ValueError):
                tools.execute(g, side, x)
