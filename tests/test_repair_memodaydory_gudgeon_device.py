"""Hand fixtures only. No split, calibration panel or secret required."""

import unittest

import rtm_repair_memodaydory_gudgeon_device as device


class GudgeonDevice(unittest.TestCase):
    def test_copy(self):
        self.assertEqual(device._signals(0, 1, 0, 0), [1, 0])
        self.assertEqual(device._signals(0, 1, 1, 0), [1, 1])
        self.assertEqual(device._signals(1, 0, 1, 1), [1, 1])
        self.assertEqual(device._signals(1, 0, 0, 1), [1, 0])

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

    def test_order_negation(self):
        request = device._render(True, 0, 0, 0, 1, 1, 1, 0, 1)
        self.assertLess(request.index("B wants"), request.index("A wants"))
        self.assertIn("B wants it enabled, not disabled", request)
        self.assertTrue(request.endswith("Reverse the chosen state."))

    def test_intervention_labels(self):
        group = ([1, 1, 1, 1], [0, 1, 1, 1])
        self.assertEqual(device._training(0, 1, 1, group), ([0, 1, 1, 0], [0, 1]))
        self.assertEqual(device._training(1, 0, 2, group), ([1, 0, 0, 0], [0, 0]))
        self.assertEqual(device._training(1, 0, 3, group), ([1, 0, 1, 1], [1, 1]))

    def test_channels(self):
        for train, phase in ((True, "probes"), (True, "targets"), (False, "train")):
            with self.assertRaises(ValueError):
                device._validate(bytes(32), train, phase)
        with self.assertRaises(ValueError):
            device._validate(b"short", False, "visible")
