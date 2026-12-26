import unittest

import rtm_repair_memodaydory_basalt as b
import torch


class TestBasalt(unittest.TestCase):
    def move(self, beta, key, decay=0):
        data = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=b.u.DT)
        k = torch.tensor(key, dtype=b.u.DT).reshape(1, -1, 1, 2)
        out = b.propagate(
            data,
            torch.tensor([[decay]], dtype=b.u.DT),
            torch.tensor([beta], dtype=b.u.DT),
            k,
        )
        return out.flatten().tolist()

    def test_none(self):
        self.assertEqual(self.move([0], [1, 0]), [1, 2, 3, 4])

    def test_row(self):
        self.assertEqual(self.move([1], [1, 0]), [0, 0, 3, 4])

    def test_frac(self):
        self.assertEqual(self.move([0.5], [0, 1]), [1, 2, 1.5, 2])

    def test_order(self):
        self.assertEqual(self.move([1, 1], [1, 0, 0, 1]), [0] * 4)
