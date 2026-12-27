import unittest

import rtm_repair_memodaydory_treemartin as t
import torch


class Comparison(unittest.TestCase):
    def test_distance(self):
        g = torch.Generator().manual_seed(42009001)
        for close in (False, True):
            x, y = t.comparison(g, t.e.stream(g, 20)[0], close)
            diff = x[torch.arange(20), x[:, 7, :2].argmax(1), 2] - x[:, 7, 2]
            self.assertTrue(torch.equal(y, diff.sign()))
            self.assertEqual(
                torch.allclose(diff.abs(), torch.full_like(y, 0.02)), close
            )
            self.assertEqual(set(y.tolist()), {-1.0, 1.0})
