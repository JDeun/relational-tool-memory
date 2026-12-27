import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_bluebill_device as d


class Device(unittest.TestCase):
    def test_isolation(self):
        self.assertEqual(d.probes(1, 0, 1, [0, 1, 0, 1]), [1, 0, 1, 1])
        self.assertEqual(d.contrast(1, 1, 0, 0, 1), (0, [0, 1, 0]))
        self.assertEqual(d.contrast(1, 0, 1, 0, 0), (0, [1, 1, 0]))
        self.assertEqual(d.contrast(1, 0, 3, 0, 0), (1, [1, 1, 1]))

    def test_separate(self):
        for ko in (0, 1):
            self.assertEqual(len({n[ko] for group in d.NAMES for n in group}), 16)
            for j in range(2):
                self.assertEqual(
                    len({d.command(j, ko, a, b) for a in range(2) for b in range(2)}), 4
                )

    def test_mode_assignment(self):
        # Within either drift class the four tools have different sign/copy pairs.
        modes = [
            [(0, 0, 0, 0), (1, 0, 0, 0)],
            [(1, 0, 0, 1), (0, 0, 0, 1)],
            [(1, 1, 0, 0), (0, 1, 0, 0)],
            [(0, 1, 0, 1), (1, 1, 0, 1)],
        ]
        self.assertEqual(
            d.assign(modes, (10, 6, 1, 15)), [[10, 15], [6, 1], [1, 6], [15, 10]]
        )

    def test_paired_actuation(self):
        with (
            patch.object(d.t, "_mask", return_value=[1, 0]) as mask,
            patch.object(d.t, "_shuffle", side_effect=lambda k, path, x: x),
        ):
            self.assertEqual(d.paired(None, 0, 1, 1), [[0, 1], [0, 0], [1, 0], [1, 1]])
            self.assertEqual(mask.call_count, 2)
            self.assertNotEqual(
                mask.call_args_list[0][0][1], mask.call_args_list[1][0][1]
            )
            self.assertEqual(d.record(None, 1, 0, (1, 1, 0, 1)), [[0, 1], [0, 0]])
            self.assertEqual(mask.call_args[0][-1], 4)
            d.record(None, 1, 0, (1, 1, 1, 1))
            self.assertEqual(mask.call_args[0][-1], 6)

    def test_directional_negation(self):
        self.assertEqual(d.command(0, 0, 0, 1), "Not open.")
        self.assertEqual(d.command(1, 1, 1, 1), "닫힘 제외.")
        for ko in (0, 1):
            x, y = [
                d.render(split, 0, ko, 1, 0, 0, 0, 0, 1).split(" | ")
                for split in (0, 1)
            ]
            self.assertNotEqual(x[0], y[0])
            self.assertEqual(x[1:], y[1:])
