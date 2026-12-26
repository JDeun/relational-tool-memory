import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_fomalhaut as f
import torch


class TestShared(unittest.TestCase):
    def test_mask(self):
        out = f.table({"masks": [3], "beliefs": [0.25, 0.75]})
        self.assertEqual(out[:4], [Q(1, 4), Q(3, 4), Q(3, 4), Q(1, 4)])

    def test_rates(self):
        for a, b in f.RATES.values():
            self.assertEqual(a + b, 1)
            self.assertLess(a, b)

    def test_read_only(self):
        x = f.y.signs(torch.tensor([1, 3]))
        ctx = f.u.context(81, x)
        t = torch.arange(33, dtype=f.u.DT) / 67
        w = f.y.write(ctx[1], x, t)
        saved = w.clone()
        p = f.b.decode(ctx, w, t)
        self.assertEqual(p.shape, (2, 2))
        self.assertTrue(torch.equal(w, saved))

    def test_reverse(self):
        m = (1, 2, 4)
        self.assertEqual(f.s.encode(32, m), 0)
        self.assertEqual(f.s.encode(2, m), 2)

    def test_distinct(self):
        self.assertFalse(set(f.RATES["train"]) & set(f.RATES["heldout"]))
