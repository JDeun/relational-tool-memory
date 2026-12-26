"""Check actual operation semantics, endpoint swaps and probe separation."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_aliasbind_tools as tools


class AliasTools(unittest.TestCase):
    def test_replay_every_endpoint(self):
        inputs, outputs = tools.library()
        self.assertEqual(inputs.shape, (8, 4))
        self.assertEqual(outputs.shape, (8, 2, 2, 4))
        self.assertEqual((inputs.dtype.kind, outputs.dtype.kind), ("U", "U"))
        self.assertEqual(len(set(inputs.flat)), 32)
        np.testing.assert_array_equal(outputs[:, 0], outputs[:, 1, ::-1])
        np.testing.assert_array_equal(outputs[:, :, 0, 0], outputs[:, :, 1, 0])
        self.assertTrue((outputs[:, :, 0, 1:] != outputs[:, :, 1, 1:]).all())
        for g, m, e, s in np.ndindex(outputs.shape):
            self.assertEqual(
                tools.call(g, m, e, s), (inputs[g, s], outputs[g, m, e, s])
            )

    def test_normal_functions(self):
        inputs, outputs = tools.library()
        for s in range(4):
            x = inputs[:, s]
            y = outputs[:, 0, :, s]
            bits = format(int(x[0]), "b")
            self.assertEqual(list(map(int, y[0])), [bits.count("1"), len(bits)])
            self.assertEqual(y[1].tolist(), [x[1].lstrip(), x[1].rstrip()])
            data = json.loads(x[2])
            for text, aggregate in zip(y[2], (sum, max), strict=True):
                expected = [aggregate(data[:i]) for i in range(1, len(data) + 1)]
                self.assertEqual(json.loads(text), expected)
            data = sorted(json.loads(x[3]))
            middle = [data[(len(data) - 1) // 2], data[len(data) // 2]]
            self.assertEqual(list(map(int, y[3])), middle)
            data, key = json.loads(x[4])
            self.assertEqual(data, sorted(data))
            self.assertEqual(
                list(map(int, y[4])),
                [sum(n < key for n in data), sum(n <= key for n in data)],
            )
            self.assertEqual(list(map(json.loads, y[5])), [s == 0, True])
            value = float(x[6])
            self.assertEqual(list(map(int, y[6])), [round(value), int(value + 0.5)])
            a, b = json.loads(x[7])
            divisor = max(i for i in range(1, a + 1) if a % i == b % i == 0)
            self.assertEqual(list(map(int, y[7])), [divisor, a * b // divisor])

    def test_reject_invalid_indices(self):
        for i, stop in enumerate((8, 2, 2, 4)):
            for bad in (-1, stop, 1.0, "0", None):
                args = [0] * 4
                args[i] = bad
                with self.subTest(args=args), self.assertRaises(ValueError):
                    tools.call(*args)

    def test_reject_inconsistent_traces(self):
        original = tools.call
        for fault in ("input", "swap", "passive", "active", "duplicate"):

            def altered(g, m, e, s, fault=fault):
                x, y = original(g, m, e, s)
                if fault == "input":
                    return x + str(m), y
                if fault == "swap":
                    return original(g, 0, e, s)
                if fault == "passive":
                    return x, str(m ^ e)
                if fault == "active":
                    return x, "same"
                return "duplicate", y

            with (
                self.subTest(fault=fault),
                patch.object(tools, "call", side_effect=altered),
                self.assertRaises(ValueError),
            ):
                tools.library()

    def test_reexecutes_function(self):
        with patch.object(tools.math, "lcm", return_value=1024) as execute:
            self.assertEqual(tools.call(7, 1, 0, 1), ("[16,20]", "1024"))
            self.assertEqual(tools.call(7, 0, 1, 1), ("[16,20]", "1024"))
            self.assertEqual(execute.call_count, 2)
