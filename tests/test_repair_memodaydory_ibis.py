import unittest
from math import prod

import rtm_repair_memodaydory_ibis as i


class Ibis(unittest.TestCase):
    def test_controls(self):
        d = i.device(1752199, 2)
        self.assertEqual(len(d["rows"]), 32)
        for row in d["rows"]:
            ref = [
                prod(v for j, v in enumerate(row[:4]) if mask & (1 << j))
                for mask in i.MASKS
            ]
            self.assertEqual(tuple(ref), i.signals(*row[:4]))

    def test_link(self):
        hw = i.Hardware(tuple(range(8)), (1, 1, 1, 1, -1, 1, 1, 1))
        control = (1, 1, 1, 1)
        self.assertEqual(i.read(hw, control, (1,) * 8, 0)[4:6], [-1, 1])
        self.assertEqual(i.read(hw, control, (1,) * 8, 1)[4:6], [-1, -1])

    def test_bad(self):
        with self.assertRaises(ValueError):
            i.device(1, 0)
