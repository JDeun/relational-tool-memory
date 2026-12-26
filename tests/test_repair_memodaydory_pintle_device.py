"""Tiny PINTLE helper cases. No experimental generation."""

import unittest

import rtm_repair_memodaydory_pintle_device as device


class PintleDevice(unittest.TestCase):
    def test_visibility(self):
        for train, phase in (
            (True, "targets"),
            (True, "probes"),
            (False, "train"),
            (False, "score"),
        ):
            with self.assertRaises(ValueError):
                device._validate(bytes(32), train, phase)
        with self.assertRaises(ValueError):
            device._validate(b"short", True, "visible")

    def test_correction(self):
        self.assertEqual([device._edit(c, 0) for c in range(4)], [0, 1, 0, 1])
        self.assertEqual([device._edit(c, 1) for c in range(4)], [1, 0, 0, 1])

    def test_policy_then_force(self):
        self.assertEqual(device._actuate(1, 1, 0, 1), 0)
        self.assertEqual(device._actuate(1, 1, 0, 0), 1)
        self.assertEqual(device._actuate(1, 1, 3, 1), 1)
        self.assertEqual(device._actuate(0, 1, 2, 1), 0)

    def test_unary_and_clean(self):
        self.assertEqual(
            device._training(0, 1, 1, [[1, 1, 1], [0, 1, 1]]), ([0, 1, 1, 0], [0, 1])
        )
        self.assertEqual(
            device._training(1, 0, 2, [[0, 1, 1], [1, 0, 0]]), ([1, 0, 0, 0], [0, 0])
        )

    def test_edit_in_isolation(self):
        base = device._render(True, 1, 0, 0, 1, 0)
        changed = device._render(True, 1, 0, 0, 1, 3)
        self.assertEqual(base[:3], changed[:3])
        self.assertNotEqual(base[3], changed[3])
        self.assertTrue(all(base))
