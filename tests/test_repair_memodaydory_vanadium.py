import unittest
from itertools import product

import rtm_repair_memodaydory_vanadium as v
import torch


class Vanadium(unittest.TestCase):
    def test_duplicates(self):
        a = torch.tensor(list(product((-1, 1), repeat=3)))
        fields = a[:, [2, 2, 1, 0, 1, 0], None]
        self.assertEqual(v.families(fields), [[0, 1], [2, 4], [3, 5]])

    def test_recover(self):
        a = torch.tensor(list(product((-1, 1), repeat=3)))
        x, y, z = a.unbind(1)
        truth = torch.stack((-x * z, y * z, x * y, z), 1)
        _, rule, _ = v.discover(a[:, :, None], truth)
        self.assertEqual(rule, [((0, 2), -1), ((1, 2), 1), ((0, 1), 1), ((2,), 1)])

    def test_input(self):
        row = torch.tensor([[3, 1, -3]], dtype=v.DT)
        self.assertEqual(v.factors(row, [([0, 2], -1)]).item(), 1)

    def test_group(self):
        a, b, c = v.draw(17, 4)
        self.assertEqual(a.shape, (4, 3, 3))
        self.assertEqual(sorted(b.tolist()), list(range(6)))
        self.assertTrue(torch.equal(c[:, 0] * c[:, 1], c[:, 2]))

    def test_sign(self):
        vec = torch.ones(1, 4, dtype=v.DT)
        self.assertTrue(bool((v.linear(vec, torch.ones(8)) > 0).all()))
