"""Check paired settings independently of the experiment controller."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_glass_tools as tools


class GlassTools(unittest.TestCase):
    def test_complete_and_replayable(self):
        x, y = tools.library()
        self.assertEqual(len(set(tools.DESCRIPTIONS)), 8)
        self.assertEqual(x.shape, (8, 3))
        self.assertEqual(y.shape, (8, 3, 2))
        self.assertEqual((x.dtype.kind, y.dtype.kind), ("U", "U"))
        self.assertEqual(len(set(x.flat)), 24)
        self.assertTrue((y[..., 0] != y[..., 1]).all())
        for i, j, k in np.ndindex(y.shape):
            pair = tools.call(i, k, j)
            self.assertEqual(pair, (x[i, j], y[i, j, k]))
            self.assertEqual(json.loads(json.dumps(pair)), list(pair))

    def test_option_meanings(self):
        x, y = tools.library()
        for j in range(3):
            label, word = x[0, j].split("\t")
            self.assertEqual(y[0, j].tolist(), [label.ljust(n) + word for n in (8, 4)])
            roster = json.loads(x[1, j])
            off, on = map(json.loads, y[1, j])
            self.assertEqual(off, roster[1:] + roster[:1])
            self.assertEqual(on, roster[-1:] + roster[:-1])
            a, b, c, d, e = sorted(json.loads(x[2, j]))
            off, on = map(json.loads, y[2, j])
            self.assertEqual(off, [(a + b) / 2, c, (d + e) / 2])
            self.assertEqual(on, [b, c, d])
            off, on = y[3, j]
            self.assertEqual(off, x[3, j])
            self.assertEqual(on.replace(",", ""), off)
            self.assertRegex(on, r"^-?\d{1,3}(,\d{3})+$")
            names = json.loads(x[4, j])
            off, on = map(json.loads, y[4, j])
            self.assertEqual(off, [n for n in names if n.endswith(".txt")])
            self.assertEqual(on, [n for n in names if n.endswith((".txt", ".txt.bak"))])
            a, b, c = json.loads(x[5, j])
            self.assertEqual(list(map(int, y[5, j])), [a * b * c, 2 * a * b * c])
            rows = json.loads(x[6, j])
            off, on = map(json.loads, y[6, j])
            self.assertEqual(off, [v for row in rows for v in row])
            self.assertEqual(on, [row[k] for k in range(len(rows[0])) for row in rows])
            n, size = json.loads(x[7, j])
            off, on = map(json.loads, y[7, j])
            self.assertEqual(off, n // size)
            self.assertEqual(on, [off, n % size])

    def test_reject_invalid_calls_and_collisions(self):
        for i, bound in enumerate((8, 2, 3)):
            for bad in (-1, bound, 0.0, "1"):
                args = [0, 0, 0]
                args[i] = bad
                with self.subTest(args=args), self.assertRaises(ValueError):
                    tools.call(*args)
        with (
            patch.object(tools, "call", return_value=("x", "y")),
            self.assertRaises(ValueError),
        ):
            tools.library()
        with (
            patch.object(tools, "call", side_effect=lambda i, k, j: ("x", str(k))),
            self.assertRaises(ValueError),
        ):
            tools.library()
