"""Check paired function meanings, blind inputs and exact Unicode output."""

import json
import unicodedata
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_aliasbind_tools as previous
import rtm_repair_casewrite_tools as tools


class CaseWriteTools(unittest.TestCase):
    def test_all_traces(self):
        x, y = tools.library()
        self.assertEqual(x.shape, (8, 4))
        self.assertEqual(y.shape, (8, 2, 2, 4))
        self.assertEqual((x.dtype.kind, y.dtype.kind), ("U", "U"))
        self.assertEqual(len(set(x.flat)), x.size)
        old_x, old_y = previous.library()
        self.assertTrue(set(x.flat).isdisjoint(old_x.flat))
        self.assertTrue(set(y.flat).isdisjoint(old_y.flat))
        np.testing.assert_array_equal(y[:, 0], y[:, 1, ::-1])
        np.testing.assert_array_equal(y[:, :, 0, 0], y[:, :, 1, 0])
        self.assertTrue((y[:, :, 0, 1:] != y[:, :, 1, 1:]).all())
        for g, m, e, s in np.ndindex(y.shape):
            self.assertEqual(tools.call(g, m, e, s), (x[g, s], y[g, m, e, s]))

    def test_meanings(self):
        inputs, outputs = tools.library()
        quoted = (
            ["north", "west", "port"],
            ["blue", "lake,park", "south"],
            ["stone,wood", "garden", "iron"],
            ["concert", "evening", 'room "B",level 4'],
        )
        for s in range(4):
            x = inputs[:, s]
            y = outputs[:, 0, :, s]
            values = json.loads(x[0])
            self.assertEqual(
                list(map(int, y[0])), [sum(map(abs, values)), abs(sum(values))]
            )
            self.assertEqual(y[1].tolist(), [x[1].lower(), x[1].casefold()])
            numbers = json.loads(x[2])
            self.assertTrue(all(n.isdecimal() and int(n) > 0 for n in numbers))
            self.assertEqual(json.loads(y[2, 0]), sorted(numbers, key=int))
            self.assertEqual(json.loads(y[2, 1]), sorted(numbers))
            value = float(x[3])
            self.assertFalse(value.is_integer())
            self.assertEqual(list(map(int, y[3])), [int(value // 1), int(value)])
            self.assertEqual(json.loads(y[4, 0]), quoted[s])
            self.assertEqual(json.loads(y[4, 1]), x[4].split(","))
            values = json.loads(x[5])
            self.assertEqual(json.loads(y[5, 0]), sorted(set(values), key=values.index))
            self.assertEqual(json.loads(y[5, 1]), sorted(set(values)))
            sample = json.loads(x[6])
            mean = sum(sample) / len(sample)
            ss = sum((v - mean) ** 2 for v in sample)
            for j in (0, 1):
                self.assertAlmostEqual(float(y[6, j]), (ss / (len(sample) - j)) ** 0.5)
                form = ("NFC", "NFD")[j]
                self.assertEqual(y[7, j], unicodedata.normalize(form, x[7]))
        self.assertEqual(outputs[7, 0, :, 1].tolist(), ["Café", "Cafe\u0301"])

    def test_bad_indices(self):
        for i, stop in enumerate((8, 2, 2, 4)):
            for bad in (-1, stop, 1.0, "0", None):
                args = [0] * 4
                args[i] = bad
                with self.subTest(args=args), self.assertRaises(ValueError):
                    tools.call(*args)

    def test_reject_changed_probes_and_collapsed_outputs(self):
        original = tools.call

        def changed(group, mapping, endpoint, stage):
            x, y = original(group, mapping, endpoint, stage)
            return x + str(mapping), y

        with (
            patch.object(tools, "call", changed),
            self.assertRaisesRegex(ValueError, "Probe"),
        ):
            tools.library()
        with (
            patch.object(tools, "call", return_value=("a", "b")),
            self.assertRaisesRegex(ValueError, "separation"),
        ):
            tools.library()

    def test_reexecutes_actual_operation(self):
        with patch.object(tools.math, "trunc", return_value=-888) as execute:
            for m, e in ((0, 1), (1, 0)):
                self.assertEqual(tools.call(3, m, e, 1), ("-12.375", "-888"))
            self.assertEqual(execute.call_count, 2)
