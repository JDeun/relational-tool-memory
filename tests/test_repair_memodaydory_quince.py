import unittest

import rtm_repair_memodaydory_quince as q
import torch


class TestQuince(unittest.TestCase):
    def test_difference(self):
        a = torch.ones(1, 2, dtype=torch.float64)
        b = torch.tensor([[2.0**-90, 0.25]], dtype=torch.float64)
        v = q.targets(a, a, b)
        self.assertTrue(torch.equal(v["assign"], b))
        self.assertEqual(v["same"][0, 0], 0.0)
        self.assertEqual(v["same"][0, 1], 0.25)

    def test_absolute(self):
        w = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.1, 0.0, 0.3]], dtype=q.k.DT)
        u = q.l.rounded((w - 0.5) * q.l.SCALE)
        self.assertTrue(
            torch.equal(q.l.read(u, list(range(4)), "selected"), q.l.external(w, True))
        )
