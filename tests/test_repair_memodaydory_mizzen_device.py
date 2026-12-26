"""Local MIZZEN helper checks. Never build an experimental panel."""

import unittest

import rtm_repair_memodaydory_mizzen_device as device


class MizzenDevice(unittest.TestCase):
    def test_separate_channels(self):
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

    def test_transformation(self):
        self.assertEqual(device._unary(1, 1, 1), 1)
        self.assertEqual(device._unary(0, 0, 1), 1)
        self.assertEqual(device._unary(1, 1, 0), 0)

    def test_slot_and_sign(self):
        # Flipping the intended bit with the correction leaves the main verb unchanged.
        x = device._piece(True, 0, 0, 0, 1, 0, 0)
        y = device._piece(True, 0, 0, 0, 0, 0, 1)
        z = device._piece(True, 0, 0, 1, 1, 0, 0)
        self.assertEqual(x[:3], y[:3])
        self.assertNotEqual(x[3], y[3])
        self.assertNotEqual(x[1], z[1])
        self.assertEqual(x[2:], z[2:])

    def test_unseen_relation(self):
        unary, observed = device._training(
            [0, 1, 0, 1, 0, 1, 1, 0], [[4, 0, 1], [2, 1, 1], [1, 0, 0]]
        )
        self.assertEqual(unary, [1, 0])
        self.assertEqual(observed, [-1, 1, 0])

    def test_permutation(self):
        values = ["a", "b", "c", "d"]
        self.assertCountEqual(device._shuffle(b"demo", "one", values), values)
        self.assertEqual(
            device._shuffle(b"demo", "one", values),
            device._shuffle(b"demo", "one", values),
        )
