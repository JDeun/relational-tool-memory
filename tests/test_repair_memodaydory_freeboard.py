import unittest

import rtm_repair_memodaydory_freeboard as f
import torch


class TestFreeboard(unittest.TestCase):
    def test_corners(self):
        p = torch.eye(4, dtype=torch.long)
        y = f.expand(p * f.DEN)
        out = f.threshold(f.contrast(y))
        self.assertTrue(torch.equal(out, p * f.UNIT))
        self.assertTrue(f.optimal(y, f.expand(out)).all())

    def test_fixed_row(self):
        witness = f.witness()
        self.assertEqual(witness["actions"], [0, 3])
        self.assertEqual(witness["projected"][1], [f.UNIT // 4, 0, 0, 3 * f.UNIT // 4])

    def test_kkt_catches_wrong(self):
        y = f.expand(torch.eye(4, dtype=torch.long) * f.DEN)
        alt = torch.eye(4, dtype=torch.long).roll(1, 0) * f.UNIT
        self.assertFalse(f.optimal(y, f.expand(alt)).any())

    def test_scale(self):
        x = torch.tensor([[1, 1, 1, 1]]) * (f.UNIT // 4)
        y = f.expand(x) // (f.UNIT // f.DEN)
        self.assertTrue(torch.equal(x, f.threshold(f.contrast(y))))
