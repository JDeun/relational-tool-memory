import unittest

import rtm_repair_memodaydory_caisson as a
import torch


class CaissonTest(unittest.TestCase):
    def test_gap(self):
        p = torch.tensor([[0.7, 0, 0, 0.3], [0.51, 0, 0, 0.49]], dtype=torch.double)
        q = torch.tensor([[0.6, 0, 0, 0.4], [0.49, 0, 0, 0.51]], dtype=torch.double)
        v = a.margin(p, q, torch.arange(4).expand(2, -1))
        self.assertEqual((v["certified"], v["changed"], v["violation"]), (1, 1, 0))

    def test_exact(self):
        t = a.counterexample()
        self.assertEqual((t["beforeAccuracy"], t["afterAccuracy"]), ("3/4", "0"))
        self.assertEqual(t["reduction"], "27/200")

    def test_identity(self):
        q = torch.eye(4, dtype=torch.double)
        r = torch.ones_like(q) / 4
        v = a.brier(q, r, torch.zeros(4, dtype=torch.long))
        self.assertEqual(v, {"before": 1.5, "after": 0.75, "variance": 0.75})
