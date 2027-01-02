import unittest

import rtm_repair_memodaydory_scandium as c
import torch


class Scandium(unittest.TestCase):
    def test_grid(self):
        x = c.l.grid(c.RATES)
        self.assertEqual(len(x), 240)
        self.assertEqual(x[-1, -1] / 16, 29 / 64)

    def test_disjoint(self):
        self.assertFalse(set(c.s.RATES) & set(c.RATES))
        self.assertFalse(set(c.o.RATES) & set(c.RATES))
        self.assertFalse(set(c.s.SEEDS) & set(c.SEEDS))

    def test_group(self):
        x = c.l.grid(c.RATES)
        i = c.index(x)
        self.assertEqual([i[k] for k in i], list(range(len(x))))
        self.assertTrue(torch.equal(x[:, 3:5], -x[i, 3:5]))

    def test_metadata(self):
        x = c.l.grid(c.RATES)
        y = x[c.index(x)]
        self.assertTrue(torch.equal(x[:, 5:], y[:, 5:]))
        self.assertTrue(torch.equal(x[:, :3], y[:, :3]))
