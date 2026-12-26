"""REED schema and toy-only call checks."""

import unittest
from itertools import product
from unittest.mock import call, patch

import rtm_repair_memodaydory_reed_device as device


class ReedDevice(unittest.TestCase):
    def test_structure(self):
        self.assertEqual(len(set(device._TOOLS)), 8)
        self.assertEqual(len(device._FRAMES), 8)
        self.assertEqual(device._FACTORS, tuple(product((0, 1), repeat=4)))
        for ko in (0, 1):
            self.assertEqual(len({row[ko][2:] for row in device._FRAMES}), 8)
            for pair in device._FRAMES:
                self.assertEqual(len(pair), 2)
                a, b, kept, changed = pair[ko]
                self.assertNotEqual(a, b)
                self.assertNotEqual(kept, changed)
                self.assertEqual((kept.count("{}"), changed.count("{}")), (1, 1))
        with self.assertRaises(ValueError):
            device._validate(b"invalid")
        with self.assertRaises(ValueError):
            device._tools(1)

    def test_toy_order(self):
        frame = ("X", "Y", "keep {}", "alter {}")
        self.assertEqual(
            device._render("Toy", frame, (1, 0, 1, 0)),
            ["Tool Toy.", " keep Y", " alter X"],
        )
        self.assertEqual(
            device._render("Toy", frame, (0, 1, 0, 1)),
            ["도구 Toy.", " keep X", " alter Y"],
        )

    def test_one_toy_tool(self):
        secret = b"t" * 32
        with (
            patch.object(device, "_tools", return_value=[92]),
            patch.object(device.hmac, "digest", return_value=bytes([1, 1, 0])) as draw,
            patch.object(device, "_observe", wraps=device._observe) as observe,
        ):
            rows = device.calls(secret, True)
        self.assertEqual(
            draw.call_args_list,
            [
                call(secret, b"reed-v1/92/0", "sha256"),
                call(secret, b"reed-v1/92/1", "sha256"),
            ],
        )
        self.assertEqual(observe.call_count, 4)
        self.assertEqual(rows[:8], [[[1, 0, 1], [0, 1, 0]]] * 8)
        self.assertEqual(rows[8:], [[[1, 0, 1], [0, 0, 1]]] * 8)
        rows[0][0][0] = 0
        self.assertEqual(rows[1][0][0], 1)
