import unittest

import rtm_repair_memodaydory_francolin as f
import torch


class Long(unittest.TestCase):
    def test_lengths(self):
        o = f.o
        a = o.s.unit(18101698)
        d, _, _ = o.draw(18101699, 2, a, 2, 0.125, f.LENGTH)
        self.assertEqual(d.marker.shape, (2, 2, 9))
        self.assertTrue(
            torch.equal(o.accumulate(d).sum(-1), (d.report * d.marker).sum(-1))
        )

    def test_seeds(self):
        self.assertFalse(set(f.SEEDS) & set(f.o.SEEDS))
        self.assertEqual(len(f.SEEDS), 8)
