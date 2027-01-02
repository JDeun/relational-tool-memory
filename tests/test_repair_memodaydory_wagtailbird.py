import unittest

import rtm_repair_memodaydory_wagtailbird as t
import torch


class Gates(unittest.TestCase):
    def test_deterministic(self):
        g = torch.Generator().manual_seed(40409999)
        tools = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=t.D)
        a, b = t.sample(g, tools)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue((a[0, 1:] == a[0, :-1]).all())
        self.assertFalse((a[1, 1:] == a[1, :-1]).any())

    def test_missing(self):
        x = {
            "signal": torch.ones(1, 4, 5, dtype=t.D),
            "last": torch.zeros(1, 4, 3, dtype=t.D),
            "q": torch.ones(1, 3, dtype=t.D),
        }
        self.assertEqual(float(t.direct(torch.ones(5, dtype=t.D), x)), 0.0)
