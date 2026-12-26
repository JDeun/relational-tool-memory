"""Hand tests for the two label orders, independent of text or panel synthesis."""

import unittest

import rtm_repair_memodaydory_tandem_device as device


class TandemDevice(unittest.TestCase):
    def test_forced_order_is_stable(self):
        group = ([1, 1, 0, 1], [0, 1, 0, 1])
        parts, forced, observed = device._training(0, 1, 0, group)
        self.assertEqual(parts, [0, 1, 0, 1])
        self.assertEqual(forced, [0, 1])
        self.assertEqual(observed, [1, 0])
        self.assertEqual(
            device._training(0, 1, 0, group[::-1]), (parts, forced, [0, 1])
        )

    def test_reversal_and_forcing(self):
        group = ([1, 1, 1, 0], [0, 1, 1, 0])
        self.assertEqual(
            device._training(0, 1, 1, group), ([0, 1, 1, 0], [1, 0], [0, 1])
        )
        self.assertEqual(
            device._training(0, 1, 2, group), ([0, 1, 0, 0], [0, 0], [0, 0])
        )
        self.assertEqual(
            device._training(0, 1, 3, group), ([0, 1, 1, 1], [1, 1], [1, 1])
        )

    def test_layout_twins(self):
        layout = ({(1, 2): 5, (1, 1): 0}, (0, 1, 2, 3), (0, 1, 2, 3), 0)
        traits = [1, 0, 1, 1]
        first = device._style(layout, traits, 0, 1, 2)
        self.assertEqual(first, device._style(layout, traits, 1, 0, 3))
        paired = device._style(layout, [0, 0, 1, 0], 0, 1, 2)
        self.assertEqual(paired, tuple(v ^ 1 for v in first))
        self.assertEqual(
            device._style(layout, traits, 1, 0, 1),
            device._style(layout, traits, 0, 1, 1),
        )

    def test_noise_copy(self):
        self.assertEqual(device._signals(0, 1, 0, 0), [1, 0])
        self.assertEqual(device._signals(0, 1, 1, 0), [1, 1])
        self.assertEqual(device._signals(1, 0, 1, 1), [1, 1])
        self.assertEqual(device._signals(1, 0, 0, 1), [1, 0])

    def test_channel_guard(self):
        for train, phase in ((True, "probes"), (True, "targets"), (False, "train")):
            with self.assertRaises(ValueError):
                device._validate(bytes(32), train, phase)
        with self.assertRaises(ValueError):
            device._validate(b"short", False, "visible")
