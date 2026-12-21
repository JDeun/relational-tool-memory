"""R7369. Verify forward tool ambiguity, novel literals and independent probes."""

import unittest
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import rtm_repair_forward_tools as tools
import rtm_repair_rulefresh_tools as fresh
import rtm_repair_ruleprobe_tools as prior
from test_repair_followon_inputs import fields, key


def _grid(x):
    return np.array([row.split() for row in x.split("|")], dtype=int)


def _axes(x):
    matrix = _grid(x)
    return tuple(np.all(np.diff(matrix, axis=ax) > 0) for ax in (1, 0))


class ForwardTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = tools.bank()
        cls.probes = tools.probes()

    def test_names_and_seeded_inputs(self):
        self.assertEqual(np.shape(tools.NAMES), (8,))
        older = set(np.ravel(fresh.NAMES)) | set(np.ravel(prior.NAMES))
        self.assertEqual(len(set(tools.NAMES) - older), 8)
        self.assertEqual(self.bank.shape, (8, 24))
        self.assertEqual(self.bank.dtype.kind, "U")
        self.assertFalse(np.shares_memory(self.bank, tools.bank()))
        self.assertEqual(
            sha256("\n".join(self.bank.flat).encode()).hexdigest(),
            "fe53dd967efc519f82286094a44c6ae901654e3c389861f86aaf0c218c7f91b4",
        )

    def test_no_recycled_inputs_or_outputs(self):
        previous = {
            key(text)
            for module in (prior, fresh)
            for matrix in (module.bank(), module.probes().reshape(8, 8))
            for text in fields(matrix, module.execute)
        }
        fresh_values = set(map(key, fields(self.bank, tools.execute)))
        probe_values = set(map(key, fields(self.probes.reshape(8, 8), tools.execute)))
        self.assertEqual(len(fresh_values), 8 * (4 * 2 + 20 * 3))
        self.assertFalse(fresh_values & previous)
        self.assertFalse(probe_values & (fresh_values | previous))

    def test_anchors_and_informative_history(self):
        for g, row in enumerate(self.bank):
            for i, x in enumerate(row):
                anchor = i < 4
                self.assertEqual(_axes(x), (anchor, anchor))
                self.assertEqual(
                    tools.execute(g, 0, x) == tools.execute(g, 1, x), anchor
                )

    def test_independent_probe_sampling(self):
        with patch.object(
            tools, "execute", side_effect=AssertionError("No probe calls")
        ):
            probes = tools.probes()
        self.assertEqual(probes.shape, (16, 4))
        self.assertEqual(probes.dtype.kind, "U")
        self.assertEqual(len(set(probes.flat)), 64)
        self.assertFalse(np.shares_memory(self.probes, probes))
        self.assertEqual(
            sha256("\n".join(probes.flat).encode()).hexdigest(),
            "7f33a1a824dd17d4da9de59c65cb461baeb14996a3cf596a7e9de3e742fec22c",
        )
        for both, rows, columns, _ in probes:
            self.assertEqual(_axes(both), (True, True))
            self.assertEqual(_axes(rows), (True, False))
            self.assertEqual(_axes(columns), (False, True))

    def test_axis_world_and_shared_permutation(self):
        orders = ("120", "102", "012", "102", "021", "201", "210", "102")
        for g, order in enumerate(orders):
            for x in (*self.bank[g], *self.probes[2 * g : 2 * g + 2].flat):
                with self.subTest(group=g, text=x):
                    matrix = _grid(x)
                    self.assertEqual(matrix.shape, (3, 3))
                    self.assertEqual(np.unique(matrix).size, 9)
                    self.assertTrue(10 <= matrix.min() <= matrix.max() <= 99)
                    lines = matrix if g < 4 else matrix.T
                    outputs = (
                        (lines.min(1), lines[:, 0]),
                        (lines.max(1), lines[:, 2]),
                        (np.median(lines, axis=1), lines[:, 1]),
                        (np.ptp(lines, axis=1), np.abs(lines[:, 0] - lines[:, 2])),
                    )[g % 4]
                    for world, y in enumerate(outputs):
                        expected = " ".join(f"{int(y[int(i)]):03d}" for i in order)
                        self.assertEqual(tools.execute(g, world, x), expected)

    def test_invalid_inputs(self):
        text = "11 22 33|44 55 66|77 88 99"
        for g, world, x in (
            (-1, 0, text),
            (8, 1, text),
            (0, 2, text),
            (0, -1, text),
            (1, 1, ""),
            (2, 0, text.replace("11", "22")),
            (3, 0, text.replace("66", "06")),
            (4, 0, text.replace("|", ",")),
            (5, 1, text[:-1]),
            (6, 0, text + " "),
        ):
            with self.subTest(group=g, text=x), self.assertRaises(ValueError):
                tools.execute(g, world, x)
