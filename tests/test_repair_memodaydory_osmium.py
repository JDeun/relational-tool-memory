import unittest

import rtm_repair_memodaydory_osmium as o
import torch


class Osmium(unittest.TestCase):
    def test_grid(self):
        x = o.l.grid(o.RATES)
        self.assertEqual(len(x), 288)
        self.assertEqual(x[0, -1].item() / 16, 3 / 32)
        self.assertEqual(x[-1, -1].item() / 16, 13 / 32)

    def test_skip(self):
        law = o.t.Law()
        self.assertEqual(o.plans(law, "skip", 0.25, o.t.H[0]), (1,) * 8)
        self.assertEqual(o.plans(law, "skip", 0.25, o.t.H[1]), (0,) * 8)

    def test_nonpositive(self):
        self.assertEqual(o.plans(o.t.Law(), "main", -0.75, o.t.H[0]), (0,) * 8)

    def test_blind(self):
        a = torch.tensor([0.5, 0.5])
        trees = {}
        c = o.codes(a, torch.tensor([1, -1]), "main", o.t.Law(), trees)
        self.assertEqual(c["sign"], [1, -1])
        self.assertEqual(c["policy"][0], c["policy"][1])

    def test_fixed(self):
        for path, val in (("keep", 0), ("always", 1)):
            self.assertEqual(o.plans(None, path, 0, o.t.H[0]), (val,) * 8)
